"""065. Recompute displacement scores and paired errors from the raw measurements."""
import argparse
from base64 import b64decode, b64encode
import json
from math import sqrt
from pathlib import Path
from statistics import stdev

import numpy as np

from glide_experiment import fingerprint
from glide_verify import _read
from night_run import PUBLIC
from night_store import RUNS, restore
from study_review import validate
from study_runner import validate_block
from travel_experiment import SUITE
from world_run import REPORT_SPACE


FIELDS = ('study', 'base', 'observed', 'predictions')


def decode(s, n):
    """Each body has eight signed displacements in horizon, action, joint order."""
    if type(n) is not int or n < 1 or not isinstance(s, str) or len(s) != 4*((16*n+2)//3):
        raise ValueError('Expected eight int16 values per body')
    raw = b64decode(s, validate=True)
    if len(raw) != 16*n or b64encode(raw).decode() != s:
        raise ValueError('Invalid displacement encoding')
    return np.frombuffer(raw, '<i2').astype(np.int64).reshape(n, 2, 2, 2)


def _measure(row, n):
    """Check the controls and rebuild one block, independently of the runner's scorer."""
    if set(row['predictions']) != set(SUITE.groups('065')['joint']):
        raise ValueError('Unexpected forecast methods')
    actual = decode(row['observed'], n)
    pred = {m: decode(s, n) for m, s in row['predictions'].items()}
    fixed = pred['fixed_gap']
    prior = pred['action_only']
    if (not np.array_equal(pred['packed'] > 0, pred['direction_only'] > 0)
            or (pred['no_action'][:, :, 0] != pred['no_action'][:, :, 1]).any()
            or (prior != prior[:1]).any()
            or not np.array_equal(np.diff(fixed, axis=2), np.diff(prior, axis=2))
            or (np.abs(fixed.sum(2)-pred['packed'].sum(2)) > 1).any()):
        raise ValueError('Invalid signs or control predictions')

    scores = {g: {} for g in ('joint', 'later', 'trajectory', 'response', 'direction')}
    sums = {g: {} for g in ('near', 'late', 'gap', 'late_gap')}
    for m, guess in pred.items():
        delta = guess-actual
        err = np.abs(delta)
        gap = np.abs(delta[:, :, 1]-delta[:, :, 0])
        near = err[:, 0].max((1, 2)) <= 100
        late = err[:, 1].max((1, 2)) <= 200
        same = (guess[:, 0] > 0) == (actual[:, 0] > 0)
        ok = dict(joint=near, later=late, trajectory=near & late,
                  response=gap[:, 0].max(1) <= 100, direction=same.all((1, 2)))
        for g, values in ok.items():
            scores[g][m] = dict(correct=int(values.sum()), n=n)
        for g, values in zip(sums, (err[:, 0], err[:, 1], gap[:, 0], gap[:, 1]), strict=True):
            sums[g][m] = int(values.sum())
    return scores, sums


def _aggregate(blocks, n):
    if len(blocks) < 2:
        raise ValueError('Need two or more independent blocks for uncertainty')
    result = {}
    for group, methods in blocks[0].items():
        # Each action gap gives two values per body. Displacements give four.
        size = n*(2 if group in ('gap', 'late_gap') else 4)
        by = result[group] = {}
        for m in methods:
            values = [b[group][m] for b in blocks]
            gains = [b[group][m]-b[group]['packed'] for b in blocks]
            by[m] = dict(mae=sum(values)/(size*len(blocks)), gain=sum(gains)/(size*len(blocks)),
                         se=stdev(gains)/(size*sqrt(len(blocks))))
    return result


def metrics(rows, n):
    """Mean absolute error in mrad. Positive paired gains favor packed."""
    return _aggregate([_measure(row, n)[1] for row in rows], n)


def verify_evidence(summary, model, evidence):
    """Validate the raw records, every tolerance count and all reported errors."""
    cfg = summary['identity']['settings']
    study, count, n = cfg['study'], cfg['blocks'], cfg['machines']
    rows, sizes = evidence['blocks'], summary['denominators']
    if (study != '065' or summary['status'] != 'complete' or count < 2
            or summary['completed'] != count or len(summary['block_scores']) != count
            or len(rows) != count or summary['score_columns'] != SUITE.columns(study)
            or evidence['summary_digest'] != fingerprint(summary)
            or evidence['model_digest'] != summary['model_digest']
            or summary['model_digest'] != fingerprint(model)
            or evidence['digest'] != fingerprint(rows)
            or rows[0] != {k: model[k] for k in FIELDS}):
        raise ValueError('Incomplete 065 run or inconsistent summary, model or evidence')
    blocks = []
    for i, (row, scores) in enumerate(zip(rows, summary['block_scores'], strict=True)):
        if (row.keys() != set(FIELDS) or row['study'] != study
                or row['base'] != cfg['base']+i*cfg['stride']):
            raise ValueError(f'Incorrect block at index {i}')
        rebuilt, sums = _measure(row, n)
        if rebuilt != SUITE.decode(study, scores, sizes):
            raise ValueError(f'Incorrect scores for block {i}')
        blocks.append(sums)
    if evidence['metrics'] != _aggregate(blocks, n):
        raise ValueError('Incorrect paired error metrics')
    return rows


def collect(folder, commit):
    folder = folder.resolve()
    if RUNS.resolve() != RUNS or folder == RUNS or not folder.is_relative_to(RUNS):
        raise ValueError('Choose the 065 run directory under runs/')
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
        rows.append({k: data['model'][k] for k in FIELDS})
    evidence = dict(blocks=rows, digest=fingerprint(rows), model_digest=fingerprint(model),
                    summary_digest=fingerprint(summary), metrics=metrics(rows, cfg['machines']))
    verify_evidence(summary, model, evidence)
    body = json.dumps(evidence, allow_nan=False, separators=(',', ':'))+'\n'
    size = len(body.encode())
    if size > 512*1024 or size+REPORT_SPACE+sum(f.stat().st_size for f in files) >= PUBLIC:
        raise ValueError('Displacement evidence exceeds the public size budget')
    with (folder/'evidence.json').open('x', encoding='utf-8') as f:
        f.write(body)
    print('Checked 065', len(rows), 'blocks', evidence['digest'])
    print(json.dumps(evidence['metrics'], indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    collect(args.out, args.commit)
