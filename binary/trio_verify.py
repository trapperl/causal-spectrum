"""Verify all summaries and 036 proofs. Replay one block per reviewer."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import stdev

from batch_verify import _check_timing
from diagnose_verify import _check_rate
from glide_verify import _read, model_difference
from inquiry_run import check_model
from night_run import estimate
import trio_experiment as ex


def clearance(identity, smoke):
    cfg = identity['settings']
    study = cfg['study']
    refs = json.loads(ex.REFERENCE.read_text())
    ref = refs[study]
    n = cfg['smoke_machines']*ex.costs(study)
    cuda = cfg['device'] == 'cuda'
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in ex.ROOT.glob('batch_*.py')}
    if (cfg != ex.settings(study, cfg['profile'])
            or identity['trio_code'] != ex.source_hash()
            or identity['trio_reference'] != ex.fingerprint(refs)
            or identity['batch_code'] != ex.fingerprint(hashes)
            or smoke['identity'] != identity or smoke['status'] != 'ready'
            or smoke['smoke_digest'] != ref['digest'] or ref['comparisons'] != n
            or smoke['parity_comparisons'] != n or smoke['cuda_cpu_comparisons'] != (n if cuda else 0)
            or (cuda and ('RTX 4090' not in identity['versions']['device']
                          or not re.fullmatch('[0-9a-f]{40}', identity['commit'])))
            or smoke['estimated_full_seconds'] != estimate(smoke['timing_seconds'], cfg['blocks'])
            or smoke['machines_per_second'] != round(cfg['machines']/smoke['timing_seconds'], 3)):
        raise ValueError('Missing clearance or changed code, profile, fixture or machine')


def peer_sample(study):
    """The GPU host checks the exported block. The second reviewer covers a different seed."""
    return 1 + (7*int(study)) % 15


def check_pairs(study, summary):
    # Compute directly from paired proportions, independent of the runner's integer moments.
    names, scores, sizes = (summary[k] for k in ('score_columns', 'block_scores', 'denominators'))
    for g, methods in ex.groups(study).items():
        a = names.index(g+'/'+methods[0])
        for m in methods[1:]:
            b = names.index(g+'/'+m)
            delta = [(row[a]-row[b])/sizes[a] for row in scores]
            info = summary['paired'][g+'/'+methods[0]+'-'+m]
            _check_rate(info['gain'], math.fsum(delta)/len(delta))
            _check_rate(info['se'], stdev(delta)/math.sqrt(len(delta)))


def check_equations(base, n, ledger, scores, sizes, model):
    import trio_math as laws
    import trio_polynomial

    if (len(ledger) != len(scores) or not ledger or ledger[0] != ex.proof_rows(model, n)):
        raise ValueError('Missing equations or inconsistent export')
    for i, rows in enumerate(ledger):
        if len(rows) != n:
            raise ValueError('Wrong number of equations')
        proofs = [list(map(int, row.split())) for row in rows]
        totals = ex.decode('036', scores[i], sizes)
        if not laws.verify_proofs(base+100*i, proofs, totals):
            raise ValueError('Equation check failed')
        trio_polynomial.check(base+100*i, proofs, totals)


def validate(summary, smoke, model, commit=None):
    identity = summary['identity']
    cfg = identity['settings']
    study, count, n = cfg['study'], cfg['blocks'], cfg['machines']
    if commit is not None and (identity['commit'] != commit or cfg['profile'] != 'overnight'):
        raise ValueError('Expected the pinned GPU result')
    clearance(identity, smoke)
    check_model(model)
    names = ex.columns(study)
    scores, sizes = summary['block_scores'], summary['denominators']
    digests = summary['block_digests']
    if (summary['status'] != 'complete' or summary['completed'] != count
            or summary['score_columns'] != names or len(scores) != count
            or summary['estimate_seconds'] != smoke['estimated_full_seconds']
            or summary['smoke'] != smoke['smoke_digest']
            or summary['model_digest'] != ex.fingerprint(model)
            or len(digests) != count or summary['digest'] != ex.fingerprint(digests)
            or any(not re.fullmatch('[0-9a-f]{64}', h) for h in digests)
            or not 0 <= summary['resources']['cuda_reserved_peak_bytes'] <= cfg['cuda_allocator_bytes']
            or not 0 < summary['resources']['host_peak_bytes'] < 14*2**30):
        raise ValueError('Incomplete study, invalid metadata or missing model')
    _check_timing(summary, count, n)
    for key, actual in ex.aggregate(study, scores, sizes).items():
        if summary[key] != actual:
            raise ValueError('Mismatch in '+key)
    check_pairs(study, summary)
    if study == '036' and model.get('base') != cfg['base']:
        raise ValueError('Wrong first seed')
    if study in ('035', '036', '037'):
        if not ex.module(study).verify_model(study, model):
            raise ValueError('Invalid example')
    if study == '036':
        check_equations(cfg['base'], n, summary['proofs'], scores, sizes, model)
    return cfg


def verify(folder, *, commit=None, peer=False, trace=None):
    summary, smoke, model = [_read(folder/(file+'.json')) for file in ('summary', 'smoke', 'model')]
    cfg = validate(summary, smoke, model, commit)
    study = cfg['study']
    i = min(peer_sample(study), cfg['blocks']-1) if peer else 0
    base = cfg['base']+cfg['stride']*i
    data = ex.block(study, base, cfg['machines'], trace=trace)
    if (data['fixture'] != summary['block_digests'][i] or data['sizes'] != summary['denominators']):
        raise ValueError('Wrong fixture or sample sizes')
    drift = model_difference(model, data['model']) if i == 0 else None
    if study == '036' and ex.proof_rows(data['model'], cfg['machines']) != summary['proofs'][i]:
        raise ValueError('Sampled integer proposals differ')
    actual, reported = data['scores'], summary['block_scores'][i]
    diff = [abs(a-b) for a, b in zip(actual, reported)]
    if any(100*d > size for d, size in zip(diff, data['sizes'])):
        raise ValueError('Sampled score differs by over one percentage point')
    return dict(study=study, blocks=cfg['blocks'], pairs=len(summary['paired']),
                equations_checked=cfg['machines']*cfg['blocks'] if study == '036' else 0,
                index=i, base=base, replayed_cells=len(diff), changed_cells=sum(d != 0 for d in diff),
                max_count_error=max(diff), max_model_error=drift)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit', help='Require a full run at this revision')
    parser.add_argument('--peer', action='store_true', help='Check a second independent block')
    options = parser.parse_args()
    print(json.dumps(verify(options.out, commit=options.commit, peer=options.peer), sort_keys=True))
