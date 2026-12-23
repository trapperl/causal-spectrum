"""068–069. Audit paired angle forecasts, whole paths and final motor responses."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import stdev

import numpy as np

from glide_experiment import fingerprint
from glide_verify import _read
from horizon_analysis import contrasts
from horizon_experiment import SUITE
from night_run import PUBLIC
from night_store import RUNS, restore
from rollout_audit import FIELDS, _readings, _check_actions
from study_review import validate
from study_runner import validate_block
from world_run import REPORT_SPACE


SCORED = {'068': (1, 2, 4, 8), '069': (8, 16, 24, 32)}
MEASURED = {'068': (1, 2, 4, 8), '069': (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)}


def decode(s, n, steps=8):
    """Widen the little-endian angle pairs before computing differences."""
    if type(n) is not int or n < 2 or n % 2 or type(steps) is not int or steps not in (8, 32):
        raise ValueError('Expected pairs of eight- or 32-step paths')
    return _readings(s, n*steps//8).reshape(n, steps, 2)


def _plans(s, n, steps):
    """Check the common prefix, the fork and every four-command hold."""
    if (not isinstance(s, str) or len(s) != n*steps//4
            or set(s)-set('0123456789abcdef')):
        raise ValueError('Invalid command encoding')
    raw = np.frombuffer(bytes.fromhex(s), np.uint8).reshape(n, steps//8)
    _check_actions(raw[:, 0].tobytes().hex(), n)
    if steps == 32:
        bits = np.unpackbits(raw, axis=1, bitorder='little')
        holds = bits[:, 4:].reshape(n, 7, 4)
        plan = holds[:, :, 0]
        if ((holds != plan[:, :, None]).any() or (plan[::2] == plan[1::2]).any()
                or ((plan[:, 1:] != plan[:, :-1]).sum(1) < 2).any()):
            raise ValueError('Invalid holds, fork or change count')


def _measure(row, n):
    """Rebuild each body score and error sum from raw predictions and observations."""
    study = row['study']
    if study not in SCORED or set(row['predictions']) != set(SUITE.groups(study)['step8'])-{'hold'}:
        raise ValueError('Unexpected study or forecast methods')
    steps = SCORED[study][-1]
    actual = decode(row['observed'], n, steps)
    initial = _readings(row['initial'], n//2)
    _plans(row['actions'], n, steps)
    # Sampled replay checks the full digest. Raw public angle records omit rates.
    digest = row['state_digest']
    if not isinstance(digest, str) or len(digest) != 64 or set(digest)-set('0123456789abcdef'):
        raise ValueError('Invalid full state digest')
    pred = {m: decode(s, n, steps) for m, s in row['predictions'].items()}
    last = np.repeat(initial[:, None, -4:-2], 2, axis=0)
    pred['hold'] = np.broadcast_to(last, actual.shape)
    for angles in (actual, *pred.values()):
        if not np.array_equal(angles[::2, :4], angles[1::2, :4]):
            raise ValueError('Branches diverged before the fork')
    if not np.array_equal(pred['no_action'][::2], pred['no_action'][1::2]):
        raise ValueError('An action-independent forecast changed between branches')
    if study == '069' and not np.array_equal(pred['refreshed'][:, 0], pred['compact'][:, 0]):
        raise ValueError('Refreshed diagnostic must share the first forecast')

    scores = {f'step{i}': {} for i in SCORED[study]}
    sums = {f'step{i}': {} for i in MEASURED[study]}
    scores.update(path={}, effect={})
    if study == '069':
        sums['early'] = {}
    sums.update(tail={}, effect={}, shoulder={}, elbow={})
    tail_start = 4 if steps == 8 else 24
    for m, guess in pred.items():
        err = np.abs(guess-actual)
        gap = np.abs((guess[1::2, -1]-guess[::2, -1])-(actual[1::2, -1]-actual[::2, -1]))
        close = err.reshape(n//2, 2, steps, 2).max(axis=(1, 3)) <= 100
        ok = {f'step{i}': close[:, i-1] for i in SCORED[study]}
        ok.update(path=close.all(1), effect=(gap <= 100).all(1))
        for g, values in ok.items():
            scores[g][m] = dict(correct=int(values.sum()), n=n//2)
        for i in MEASURED[study]:
            sums[f'step{i}'][m] = int(err[:, i-1].sum())
        if study == '069':
            sums['early'][m] = int(err[:, 4:8].sum())
        sums['tail'][m] = int(err[:, tail_start:].sum())
        sums['effect'][m] = int(gap.sum())
        sums['shoulder'][m] = int(gap[:, 0].sum())
        sums['elbow'][m] = int(gap[:, 1].sum())
    return scores, sums


def _aggregate(blocks, n):
    if len(blocks) < 2 or any(b.keys() != blocks[0].keys() for b in blocks):
        raise ValueError('Need two or more blocks from the same study')
    # Two joints per trajectory. Each response uses two trajectories of one body.
    sizes = dict(early=8*n, tail=(16 if 'early' in blocks[0] else 8)*n,
                 effect=n, shoulder=n//2, elbow=n//2)
    result = {}
    for group, methods in blocks[0].items():
        size = sizes.get(group, 2*n)
        by = result[group] = {}
        for m in methods:
            values = [b[group][m] for b in blocks]
            gains = [b[group][m]-b[group]['compact'] for b in blocks]
            by[m] = dict(mae=sum(values)/(size*len(blocks)), gain=sum(gains)/(size*len(blocks)),
                         se=stdev(gains)/(size*sqrt(len(blocks))))
    return result


def metrics(rows, n):
    """Mean absolute error in mrad. Positive paired gains favor compact."""
    return _aggregate([_measure(row, n)[1] for row in rows], n)


def blind_bound(rows, n):
    """R178 triangle bound for a predictor that gives the same answer on both forks."""
    if len(rows) < 2 or len({r['study'] for r in rows}) != 1 or rows[0]['study'] not in SCORED:
        raise ValueError('Need two or more blocks from the same study')
    steps = SCORED[rows[0]['study']][-1]
    floors, gains, possible = [], [], 0
    for row in rows:
        actual = decode(row['observed'], n, steps)[:, -1]
        compact = decode(row['predictions']['compact'], n, steps)[:, -1]
        gap = np.abs(actual[1::2]-actual[::2])
        # |p-L| + |p-R| >= |R-L| for every shared prediction p.
        floor = int(gap.sum())/(2*n)
        floors.append(floor)
        gains.append(floor-int(np.abs(compact-actual).sum())/(2*n))
        possible += int((gap <= 200).all(axis=1).sum())
    count = len(rows)
    return dict(mae_floor=sum(floors)/count, gain=sum(gains)/count,
                se=stdev(gains)/sqrt(count), possible=possible, bodies=count*n//2)


def verify_evidence(summary, model, evidence):
    """Validate the raw records, every tolerance count and all reported errors."""
    cfg = summary['identity']['settings']
    study, count, n = cfg['study'], cfg['blocks'], cfg['machines']
    rows, sizes = evidence['blocks'], summary['denominators']
    if (study not in SCORED or summary['status'] != 'complete' or count < 2
            or summary['completed'] != count or len(summary['block_scores']) != count
            or len(rows) != count or summary['score_columns'] != SUITE.columns(study)
            or evidence['summary_digest'] != fingerprint(summary)
            or evidence['model_digest'] != summary['model_digest']
            or summary['model_digest'] != fingerprint(model)
            or evidence['digest'] != fingerprint(rows)
            or rows[0] != {k: model[k] for k in FIELDS}):
        raise ValueError('Incomplete horizon run or inconsistent summary, model or evidence')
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
    if evidence['contrasts'] != contrasts(rows, n, decode):
        raise ValueError('Incorrect paired history, resolution or growth contrasts')
    return rows


def collect(folder, commit):
    folder = folder.resolve()
    if RUNS.resolve() != RUNS or folder == RUNS or not folder.is_relative_to(RUNS):
        raise ValueError('Choose the horizon run directory under runs/')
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
                    blind_bound=blind_bound(rows, cfg['machines']),
                    contrasts=contrasts(rows, cfg['machines'], decode))
    verify_evidence(summary, model, evidence)
    body = json.dumps(evidence, allow_nan=False, separators=(',', ':'))+'\n'
    size = len(body.encode())
    if size > 800*1024 or size+12*1024+REPORT_SPACE+sum(f.stat().st_size for f in files) >= PUBLIC:
        raise ValueError('Horizon evidence exceeds the public size budget')
    with (folder/'evidence.json').open('x', encoding='utf-8') as f:
        f.write(body)
    print('Checked', cfg['study'], len(rows), 'blocks', evidence['digest'])
    print(json.dumps(evidence['metrics'], indent=2, allow_nan=False))
    print('Shared forecast bound', evidence['blind_bound'])
    print('Paired comparisons', evidence['contrasts'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    collect(args.out, args.commit)
