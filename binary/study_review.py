"""Check summaries, then replay only the preassigned block for this reviewer."""
from hashlib import sha256
import json
import math
import re
from statistics import stdev

from batch_verify import _check_timing
from diagnose_verify import _check_rate
from glide_verify import _read, model_difference
from inquiry_run import check_model
from night_run import estimate
from study_suite import ROOT
from glide_experiment import fingerprint
from trio_experiment import source_hash as parent_hash


def clearance(suite, identity, smoke):
    cfg = identity['settings']
    study = cfg['study']
    refs = json.loads(suite.reference.read_text())
    ref = refs[study]
    n = cfg['smoke_machines']*suite.costs(study)
    cuda = cfg['device'] == 'cuda'
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('batch_*.py')}
    if (cfg != suite.settings(study, cfg['profile'])
            or identity['trio_code'] != parent_hash()
            or identity['suite_code'] != suite.source_hash()
            or identity['suite_reference'] != fingerprint(refs)
            or identity['batch_code'] != fingerprint(hashes)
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


def check_pairs(suite, study, summary):
    # Compute directly from paired proportions, independent of the runner's integer moments.
    names, scores, sizes = (summary[k] for k in ('score_columns', 'block_scores', 'denominators'))
    for g, methods in suite.groups(study).items():
        a = names.index(g+'/'+methods[0])
        for m in methods[1:]:
            b = names.index(g+'/'+m)
            delta = [(row[a]-row[b])/sizes[a] for row in scores]
            info = summary['paired'][g+'/'+methods[0]+'-'+m]
            _check_rate(info['gain'], math.fsum(delta)/len(delta))
            _check_rate(info['se'], stdev(delta)/math.sqrt(len(delta)))


def validate(suite, summary, smoke, model, commit=None):
    identity = summary['identity']
    cfg = identity['settings']
    study, count, n = cfg['study'], cfg['blocks'], cfg['machines']
    if commit is not None and (identity['commit'] != commit or cfg['profile'] != 'overnight'):
        raise ValueError('Expected the pinned GPU result')
    clearance(suite, identity, smoke)
    check_model(model)
    names = suite.columns(study)
    scores, sizes = summary['block_scores'], summary['denominators']
    digests = summary['block_digests']
    if (summary['status'] != 'complete' or summary['completed'] != count
            or summary['score_columns'] != names or len(scores) != count
            or summary['estimate_seconds'] != smoke['estimated_full_seconds']
            or summary['smoke'] != smoke['smoke_digest']
            or summary['model_digest'] != fingerprint(model)
            or len(digests) != count or summary['digest'] != fingerprint(digests)
            or any(not re.fullmatch('[0-9a-f]{64}', h) for h in digests)
            or not 0 <= summary['resources']['cuda_reserved_peak_bytes'] <= cfg['cuda_allocator_bytes']
            or not 0 < summary['resources']['host_peak_bytes'] < 14*2**30):
        raise ValueError('Incomplete study, invalid metadata or missing model')
    _check_timing(summary, count, n)
    for key, actual in suite.aggregate(study, scores, sizes).items():
        if summary[key] != actual:
            raise ValueError('Mismatch in '+key)
    check_pairs(suite, study, summary)
    return cfg


def verify(suite, folder, *, study, commit=None, peer=False, trace=None):
    summary, smoke, model = [_read(folder/(file+'.json')) for file in ('summary', 'smoke', 'model')]
    cfg = validate(suite, summary, smoke, model, commit)
    if cfg['study'] != study:
        raise ValueError('Mislabeled study')
    i = min(peer_sample(study), cfg['blocks']-1) if peer else 0
    base = cfg['base']+cfg['stride']*i
    data = suite.block(study, base, cfg['machines'], trace=trace)
    return compare(suite, summary, model, data, i)


def compare(suite, summary, model, data, i):
    """Compare an independently computed block without rerunning its learner."""
    cfg = summary['identity']['settings']
    study = cfg['study']
    base = cfg['base']+cfg['stride']*i
    if (type(i) is not int or not 0 <= i < cfg['blocks']
            or data['study'] != study or data['base'] != base or data['n'] != cfg['machines']
            or data['comparisons'] != cfg['machines']*suite.costs(study)):
        raise ValueError('Unexpected sample or compute budget')
    suite.decode(study, data['scores'], data['sizes'])
    if (data['fixture'] != summary['block_digests'][i] or data['sizes'] != summary['denominators']):
        raise ValueError('Wrong fixture or sample sizes')
    drift = model_difference(model, data['model']) if i == 0 else None
    actual, reported = data['scores'], summary['block_scores'][i]
    diff = [abs(a-b) for a, b in zip(actual, reported, strict=True)]
    if any(100*d > size for d, size in zip(diff, data['sizes'])):
        raise ValueError('Sampled score differs by over one percentage point')
    return dict(study=study, profile=cfg['profile'], blocks=cfg['blocks'], pairs=len(summary['paired']),
                index=i, base=base, replayed_cells=len(diff), changed_cells=sum(d != 0 for d in diff),
                max_count_error=max(diff), max_model_error=drift)
