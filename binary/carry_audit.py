"""061–063. Preserve paired outcomes from completed checkpoints without new trials."""
import argparse
import json
from pathlib import Path

from carry_experiment import SUITE
from glide_experiment import fingerprint
from glide_verify import _read
from night_run import PUBLIC
from night_store import RUNS, restore
from study_review import validate
from study_runner import validate_block
from world_run import REPORT_SPACE


def verify_evidence(summary, model, evidence):
    """Check the public bit strings in original target order against all block scores."""
    cfg = summary['identity']['settings']
    study, n = cfg['study'], cfg['blocks']
    rows, sizes = evidence['blocks'], summary['denominators']
    if (summary['status'] != 'complete' or summary['completed'] != n
            or summary['score_columns'] != SUITE.columns(study)
            or len(rows) != n or len(summary['block_scores']) != n
            or evidence['summary_digest'] != fingerprint(summary)
            or evidence['digest'] != fingerprint(rows)
            or evidence['model_digest'] != summary['model_digest']
            or summary['model_digest'] != fingerprint(model)
            or model['base'] != cfg['base'] or model['study'] != study
            or model['outcomes'] != rows[0]['outcomes']):
        raise ValueError('Incomplete study or mismatched summary, model or evidence')
    groups = SUITE.groups(study)
    for i, row in enumerate(rows):
        cells = row['outcomes']
        if (row['study'] != study or row['base'] != cfg['base']+i*cfg['stride']
                or cells.keys() != groups.keys()
                or any(set(cells[g]) != set(methods) for g, methods in groups.items())):
            raise ValueError('Wrong block or score schema')
        scores = summary['block_scores'][i]
        SUITE.decode(study, scores, sizes)
        for key, count, size in zip(summary['score_columns'], scores, sizes, strict=True):
            group, method = key.split('/')
            bits = cells[group][method]
            if (not isinstance(bits, str) or len(bits) != size or set(bits)-{'0', '1'}
                    or bits.count('1') != count):
                raise ValueError(f'Incorrect outcomes in block {i} for {key}')
    return rows


def collect(folder, commit):
    folder = folder.resolve()
    if RUNS.resolve() != RUNS or folder == RUNS or not folder.is_relative_to(RUNS):
        raise ValueError('Choose a study directory under runs/')
    files = [folder/(k+'.json') for k in ('summary', 'smoke', 'model')]
    summary, smoke, model = map(_read, files)
    cfg = validate(SUITE, summary, smoke, model, commit)
    plan = restore(folder/'plan.gz')
    if fingerprint(plan) != summary['plan'] or plan['smoke'] != smoke:
        raise ValueError('Incorrect run plan')
    rows = []
    for i in range(cfg['blocks']):
        item = restore(folder/f'block-{i:04d}.gz')
        validate_block(SUITE, item, cfg, i, summary['plan'], summary['denominators'])
        data = item['data']
        if (data['fixture'] != summary['block_digests'][i]
                or data['scores'] != summary['block_scores'][i]
                or (i == 0 and fingerprint(data['model']) != summary['model_digest'])):
            raise ValueError('Checkpoint differs from published scores, fixture or model')
        rows.append({k: data['model'][k] for k in ('study', 'base', 'outcomes')})
    evidence = dict(blocks=rows, digest=fingerprint(rows), summary_digest=fingerprint(summary),
                    model_digest=summary['model_digest'])
    verify_evidence(summary, model, evidence)
    body = json.dumps(evidence, allow_nan=False, separators=(',', ':'))+'\n'
    size = len(body.encode())
    if size > 360*1024 or size+REPORT_SPACE+sum(f.stat().st_size for f in files) >= PUBLIC:
        raise ValueError('Evidence or public output budget exceeded')
    with (folder/'evidence.json').open('x', encoding='utf-8') as f:
        f.write(body)
    print('Checked', cfg['study'], len(rows), 'blocks', evidence['digest'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    collect(args.out, args.commit)
