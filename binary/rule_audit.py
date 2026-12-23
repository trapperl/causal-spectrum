"""067. Check paired rollout paths, score counts and prediction errors by step."""
import argparse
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
from rollout_audit import FIELDS, STEPS, _check_actions, _readings, decode
from rule_experiment import SUITE
from world_run import REPORT_SPACE


def _measure(row, n):
    """Check shared histories and rebuild one block independently of the runner."""
    if set(row['predictions']) != set(SUITE.groups('067')['step1'])-{'hold'}:
        raise ValueError('Unexpected forecast methods')
    actual = decode(row['observed'], n)
    _check_actions(row['actions'], n)
    initial = _readings(row['initial'], n//2)
    # Rates are available during sampled replay. Only the digest format is checked here.
    digest = row['state_digest']
    if not isinstance(digest, str) or len(digest) != 64 or set(digest)-set('0123456789abcdef'):
        raise ValueError('Invalid full state digest')
    pred = {m: decode(s, n) for m, s in row['predictions'].items()}
    # Recover the stationary baseline from the two latest angles.
    last = np.repeat(initial[:, None, -4:-2], 2, axis=0)
    pred['hold'] = np.broadcast_to(last, actual.shape)
    for angles in (actual, *pred.values()):
        if not np.array_equal(angles[::2, :4], angles[1::2, :4]):
            raise ValueError('Branches diverged before the fork')
    if not np.array_equal(pred['no_action'][::2], pred['no_action'][1::2]):
        raise ValueError('An action-independent forecast changed between branches')

    scores = {f'step{i}': {} for i in STEPS}
    sums = {f'step{i}': {} for i in range(1, 9)}
    scores.update(path={}, effect={})
    sums.update(tail={}, effect={})
    for m, guess in pred.items():
        delta = guess-actual
        err = np.abs(delta)
        gap = np.abs(delta[1::2, -1]-delta[::2, -1])
        # Both joints and both continuations must pass for a body to count.
        close = err.reshape(n//2, 2, 8, 2).max(axis=(1, 3)) <= 100
        ok = {f'step{i}': close[:, i-1] for i in STEPS}
        ok.update(path=close.all(1), effect=(gap <= 100).all(1))
        for g, values in ok.items():
            scores[g][m] = dict(correct=int(values.sum()), n=n//2)
        for i, value in enumerate(err.sum(axis=(0, 2)), start=1):
            sums[f'step{i}'][m] = int(value)
        sums['tail'][m] = int(err[:, 4:].sum())
        sums['effect'][m] = int(gap.sum())
    return scores, sums


def _aggregate(blocks, n):
    if len(blocks) < 2:
        raise ValueError('Need two or more independent blocks for uncertainty')
    result = {}
    for group, methods in blocks[0].items():
        # Two joints per path, four steps for tail, one gap per joint and body.
        size = {'effect': n, 'tail': 8*n}.get(group, 2*n)
        by = result[group] = {}
        for m in methods:
            values = [b[group][m] for b in blocks]
            gains = [b[group][m]-b[group]['rules'] for b in blocks]
            by[m] = dict(mae=sum(values)/(size*len(blocks)), gain=sum(gains)/(size*len(blocks)),
                         se=stdev(gains)/(size*sqrt(len(blocks))))
    return result


def metrics(rows, n):
    """Mean absolute error in mrad. Positive paired gains favor rules."""
    return _aggregate([_measure(row, n)[1] for row in rows], n)


def blind_bound(rows, n):
    """R178 triangle bound for a predictor that gives the same answer on both forks."""
    if len(rows) < 2:
        raise ValueError('Need two or more independent blocks for uncertainty')
    floors, gains, possible = [], [], 0
    for row in rows:
        actual = decode(row['observed'], n)[:, -1]
        rules = decode(row['predictions']['rules'], n)[:, -1]
        gap = np.abs(actual[1::2]-actual[::2])
        # |p-L| + |p-R| >= |R-L| for every shared prediction p.
        floor = int(gap.sum())/(2*n)
        floors.append(floor)
        gains.append(floor-int(np.abs(rules-actual).sum())/(2*n))
        possible += int((gap <= 200).all(axis=1).sum())
    count = len(rows)
    return dict(mae_floor=sum(floors)/count, gain=sum(gains)/count,
                se=stdev(gains)/sqrt(count), possible=possible, bodies=count*n//2)


def verify_evidence(summary, model, evidence):
    """Validate the raw records, every tolerance count and all reported errors."""
    cfg = summary['identity']['settings']
    study, count, n = cfg['study'], cfg['blocks'], cfg['machines']
    rows, sizes = evidence['blocks'], summary['denominators']
    if (study != '067' or summary['status'] != 'complete' or count < 2
            or summary['completed'] != count or len(summary['block_scores']) != count
            or len(rows) != count or summary['score_columns'] != SUITE.columns(study)
            or evidence['summary_digest'] != fingerprint(summary)
            or evidence['model_digest'] != summary['model_digest']
            or summary['model_digest'] != fingerprint(model)
            or evidence['digest'] != fingerprint(rows)
            or rows[0] != {k: model[k] for k in FIELDS}):
        raise ValueError('Incomplete 067 run or inconsistent summary, model or evidence')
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
    if evidence['blind_bound'] != blind_bound(rows, n):
        raise ValueError('Incorrect bound for a shared forecast')
    return rows


def collect(folder, commit):
    folder = folder.resolve()
    if RUNS.resolve() != RUNS or folder == RUNS or not folder.is_relative_to(RUNS):
        raise ValueError('Choose the 067 run directory under runs/')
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
                    summary_digest=fingerprint(summary), metrics=metrics(rows, cfg['machines']),
                    blind_bound=blind_bound(rows, cfg['machines']))
    verify_evidence(summary, model, evidence)
    body = json.dumps(evidence, allow_nan=False, separators=(',', ':'))+'\n'
    size = len(body.encode())
    if size > 768*1024 or size+8192+REPORT_SPACE+sum(f.stat().st_size for f in files) >= PUBLIC:
        raise ValueError('Rule evidence exceeds the public size budget')
    with (folder/'evidence.json').open('x', encoding='utf-8') as f:
        f.write(body)
    print('Checked 067', len(rows), 'blocks', evidence['digest'])
    print(json.dumps(evidence['metrics'], indent=2, allow_nan=False))
    print('Shared forecast bound', evidence['blind_bound'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    collect(args.out, args.commit)
