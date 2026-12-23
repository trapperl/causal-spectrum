"""064. Export and check paired, per-body prediction outcomes without replay."""
import argparse
import json
from pathlib import Path

from direct_experiment import SUITE
from glide_experiment import fingerprint
from glide_verify import _read
from night_run import PUBLIC
from night_store import RUNS, restore
from study_review import validate
from study_runner import validate_block
from world_run import REPORT_SPACE


FIELDS = ('study', 'base', 'observed', 'predictions')
# Low nibble: left shoulder, left elbow, right shoulder, right elbow.
# High nibble: the same order at the later horizon.
MASKS = dict(shoulder=5, elbow=10, left=3, right=12, joint=15, later=240, trajectory=255)


def _unpack(s, n):
    if not isinstance(s, str) or len(s) != 2*n or set(s)-set('0123456789abcdef'):
        raise ValueError('Expected one hexadecimal byte per body')
    return bytes.fromhex(s)


def outcomes(row, n):
    """Recompute correctness directly from the prediction and observation bytes."""
    actual = _unpack(row['observed'], n)
    cells = {g: {} for g in (*MASKS, 'effect')}
    for method, prediction in row['predictions'].items():
        errors = [a ^ b for a, b in zip(actual, _unpack(prediction, n), strict=True)]
        for group, mask in MASKS.items():
            cells[group][method] = ''.join('0' if d & mask else '1' for d in errors)
        # Both action effects remain correct iff the two pushes have the same
        # error pattern, even if the predicted signs were reversed for both.
        cells['effect'][method] = ''.join('0' if (d ^ (d >> 2)) & 3 else '1' for d in errors)
    return cells


def verify_evidence(summary, model, evidence):
    """Verify every saved outcome, including the pairing of individual predictions."""
    cfg = summary['identity']['settings']
    study, count = cfg['study'], cfg['blocks']
    rows, sizes = evidence['blocks'], summary['denominators']
    if (study != '064' or summary['status'] != 'complete' or count < 1
            or summary['completed'] != count or len(summary['block_scores']) != count
            or len(rows) != count or summary['score_columns'] != SUITE.columns(study)
            or evidence['summary_digest'] != fingerprint(summary)
            or evidence['model_digest'] != summary['model_digest']
            or summary['model_digest'] != fingerprint(model)
            or evidence['digest'] != fingerprint(rows)
            or rows[0] != {k: model[k] for k in FIELDS}):
        raise ValueError('Incomplete 064 run or inconsistent summary, model or evidence')
    for i, (row, scores) in enumerate(zip(rows, summary['block_scores'], strict=True)):
        expected = SUITE.decode(study, scores, sizes)
        if (row.keys() != set(FIELDS) or row['study'] != study
                or row['base'] != cfg['base']+i*cfg['stride']
                or row['predictions'].keys() != expected['joint'].keys()):
            raise ValueError(f'Incorrect block or score schema at index {i}')
        bits = outcomes(row, cfg['machines'])
        if i == 0 and bits != model['outcomes']:
            raise ValueError('Incorrect first-block outcomes')
        rebuilt = {g: {m: dict(correct=b.count('1'), n=len(b)) for m, b in arms.items()}
                   for g, arms in bits.items()}
        if rebuilt != expected:
            raise ValueError(f'Incorrect scores for block {i}')
    return rows


def collect(folder, commit):
    folder = folder.resolve()
    if RUNS.resolve() != RUNS or folder == RUNS or not folder.is_relative_to(RUNS):
        raise ValueError('Choose the 064 run directory under runs/')
    files = [folder/(name+'.json') for name in ('summary', 'smoke', 'model')]
    summary, smoke, model = map(_read, files)
    cfg = validate(SUITE, summary, smoke, model, commit)
    plan = restore(folder/'plan.gz')
    if fingerprint(plan) != summary['plan'] or plan['smoke'] != smoke:
        raise ValueError('Run plan mismatch')
    rows = []
    for i in range(cfg['blocks']):
        item = restore(folder/f'block-{i:04d}.gz')
        validate_block(SUITE, item, cfg, i, summary['plan'], summary['denominators'])
        data = item['data']
        if (data['fixture'] != summary['block_digests'][i]
                or data['scores'] != summary['block_scores'][i]
                or (i == 0 and fingerprint(data['model']) != summary['model_digest'])):
            raise ValueError(f'Checkpoint mismatch for block {i}')
        row = {k: data['model'][k] for k in FIELDS}
        if outcomes(row, cfg['machines']) != data['model']['outcomes']:
            raise ValueError(f'Inconsistent outcome bits in block {i}')
        rows.append(row)
    evidence = dict(blocks=rows, digest=fingerprint(rows), model_digest=fingerprint(model),
                    summary_digest=fingerprint(summary))
    verify_evidence(summary, model, evidence)
    body = json.dumps(evidence, allow_nan=False, separators=(',', ':'))+'\n'
    size = len(body.encode())
    if size > 360*1024 or size+REPORT_SPACE+sum(f.stat().st_size for f in files) >= PUBLIC:
        raise ValueError('Outcome evidence exceeds the public size budget')
    with (folder/'evidence.json').open('x', encoding='utf-8') as f:
        f.write(body)
    print('Checked 064', len(rows), 'blocks', evidence['digest'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    collect(args.out, args.commit)
