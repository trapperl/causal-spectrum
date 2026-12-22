"""Blind retrieval from the prior keys and a new spatial challenge."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .assoc_experiment import arrays
from .assoc_match import eligible, pick_threshold, rank
from .assoc_shift import axes, backmap
from .model import JEPA
from .motion_learn import Operators
from .motion_phase import evaluate as response_phase
from .motion_train import ALL, names, oracle
from .motion_world import move
from .train import SEEDS

NEGATIVE = ('conflict', 'continuous', 'smooth_source', 'novel')
SPATIAL = ('same', 'turn', 'move', 'both')


def score(old, a, planes, b, m):
    """All moves against all gallery views. Closed form of the 2x2 polar factor."""
    if not 3 <= m <= 16:
        return np.zeros((len(planes), len(old)))
    c = planes[:, None].swapaxes(-2, -1) @ old
    p = np.clip((c*c).sum((-2, -1)) / 2, 0., 1.)
    u, v, w, z = c.reshape(*c.shape[:2], 4).transpose(2, 0, 1)
    det = u*z - v*w
    sign = np.where(det < 0., -1., 1.)
    first = (u + sign*z) + 1j*(v - sign*w)
    length = np.abs(first)
    phase = first / np.maximum(length, 1.e-15)
    aligned = np.where(det < 0., b[m-3].conj(), b[m-3]) * phase**m
    values = p * (a[:, m-3] * aligned.conj()).real
    # A singular cross product has no unique alignment.
    values[abs(det) <= 1.e-12 * length] = 0.
    return values


def choice(tokens, values, codes):
    token, peak = rank(tokens, values.max(0))
    winners = np.flatnonzero(np.abs(values.max(1) - peak) <= 1.e-12)
    action = int(codes[winners[0]]) if len(winners) == 1 else -1
    return token, peak, action


def fixed(planes):
    # Map the incoming query back by the inverse of each candidate forward motion.
    return np.stack([move(planes.swapaxes(-1, -2), (-t) % 4, r, c).swapaxes(-1, -2)
                     for t, r, c in ALL], axis=1)


def feature_sets(teacher, out, seed):
    spaces = {}
    for key in ('hidden', 'pixels'):
        model = Operators.load(out / f'{seed}-{key}.npz')
        ref = oracle(teacher, model, key)
        # The labels name learned maps for diagnostics only. Ranking uses only scores.
        codes = names(model.operators, ref)
        spaces[key] = (model, ref, codes, names(model.primitive, ref))
    return spaces


def retrieve(folder, seed, mapping, spaces):
    old = arrays(folder/f'{seed}-store.npz')
    qs = arrays(folder/f'{seed}-queries.npz')
    tokens = old['tokens']
    result = [{} for _ in qs['count']]
    for key, (model, ref, codes, raw_codes) in spaces.items():
        prefix = 'pixel_' if key == 'pixels' else ''
        field = prefix if prefix+'count' in qs else ''
        a, b = old[prefix+'moments'], qs[prefix+'moments']
        x, y = old[prefix+'basis'], qs[prefix+'basis']
        left, right = axes(model.projection.T, x), axes(model.projection.T, y)
        orig, current = (x, y) if prefix else (axes(mapping, x), axes(mapping, y))
        programmed = fixed(current)
        for i, row in enumerate(result):
            m, strength = int(qs[field+'count'][i]), float(qs[field+'strength'][i])

            def record(method, values, labels):
                token, best, action = choice(tokens, values, labels)
                row[method] = dict(token=token, score=best, action=action,
                                   count=m, strength=strength)

            def fitted(ops):
                return score(left, a, ops @ right[i], b[i], m)

            # y=xQ for row states, hence Q times a column axis undoes the operation.
            values = fitted(model.operators)
            record(key, values, codes)
            record(key+'_static', values[:1], [0])
            record(key+'_oracle', fitted(ref), range(len(ALL)))
            record(key+'_program', score(orig, a, programmed[i], b[i], m), range(len(ALL)))
            if key == 'hidden':
                record('basic', fitted(np.concatenate([model.operators[:1], model.primitive])),
                       np.r_[0, raw_codes])
                direct = score(x, a, y[i:i+1], b[i], m)
                record('original', direct, [0])
                program = score(orig, a, programmed[i, :4], b[i], m)
                record('shift', program, range(4))
    return result


def worker(job):
    switches, association, out, seed = job
    teacher = JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
    spaces = feature_sets(teacher, out, seed)
    mapping = backmap(teacher)
    return {tag: retrieve(path, seed, mapping, spaces) for tag, path in
            [('fit', association/'fit'), ('queue', association/'queue'),
             ('transfer', association/'transfer'), ('spatial', out/'spatial')]}


def label(ranked, folder, tag):
    rows = []
    for seed, predictions in zip(SEEDS, ranked):
        truth = arrays(folder/f'{seed}-truth.npz')
        assert len(predictions[tag]) == len(truth['kind'])
        for i, row in enumerate(predictions[tag]):
            code = ALL.index(tuple(int(truth[k][i]) for k in ('turns', 'row', 'col'))) if tag == 'spatial' else -1
            rows.append(dict(kind=str(truth['kind'][i]), target=str(truth['target'][i]),
                             k=int(truth['count'][i]), code=code, seed=seed, results=row))
    return rows


def right(row, pred):
    return row['kind'] not in NEGATIVE and pred['token'] == row['target'] and pred['count'] == row['k']


def calibrate(rows):
    cuts = {}
    for method in rows[0]['results']:
        # Every calibration panel is discrete and already passes the original
        # gate with the correct order. This is a supervised matching cutoff.
        values, utility = [], []
        for row in rows:
            pred = row['results'][method]
            assert row['k'] == pred['count'] and eligible(pred)
            if pred['token'] is not None:
                values.append(pred['score'])
                utility.append(1 if right(row, pred) else -2)
        cuts[method] = pick_threshold(values, utility)
    return cuts


def outcomes(rows, method, cut):
    preds = [row['results'][method] for row in rows]
    accept = np.array([eligible(v) and v['token'] is not None and v['score'] >= cut for v in preds])
    ok = np.array([right(r, p) for r, p in zip(rows, preds)])
    motion = np.array([r['code'] >= 0 and r['code'] == p['action'] for r, p in zip(rows, preds)])
    return dict(n=len(rows), first=int(ok.sum()), correct=int((ok & accept).sum()),
                false=int((~ok & accept).sum()), withheld=int((~accept).sum()),
                joint_first=int((ok & motion).sum()), joint_correct=int((ok & motion & accept).sum()))


def summarize(rows, cuts, tag):
    groups = {kind: [r for r in rows if r['kind'] == kind] for kind in sorted({r['kind'] for r in rows})}
    groups['decoys'] = [r for r in rows if r['kind'] in NEGATIVE]
    if tag == 'spatial':
        moved = [r for r in rows if r['kind'] in SPATIAL[1:]]
        groups['transformed'] = moved
        for k in (3, 4, 6, 8):
            groups['k'+str(k)] = [r for r in moved if r['k'] == k]
        for s in SEEDS:
            groups['seed'+str(s)] = [r for r in moved if r['seed'] == s]
    return {name: {k: outcomes(g, name, cut) for k, g in groups.items()}
            for name, cut in cuts.items()}


def aggregate(training):
    result = {}
    for tag, methods in training[0]['forecasts'].items():
        result[tag] = {}
        for method in methods:
            a = [s['forecasts'][tag][method] for s in training]
            n = sum(s['n'] for s in a)
            result[tag][method] = dict(n=n, cosine=sum(s['cosine_sum'] for s in a)/n,
                                       relative_mse=sum(s['relative_sse'] for s in a)/n)
    return result


def evaluate(switches, association, out, workers, predictions=None):
    training = json.loads((out/'training.json').read_text())
    report = dict(learning={str(r['seed']): r['fit'] for r in training},
                  forecast=aggregate(training))
    with ProcessPoolExecutor(workers) as pool:
        ranked = list(pool.map(worker, [(switches, association, out, s) for s in SEEDS]))
    cuts = calibrate(label(ranked, association/'fit', 'fit'))
    report['thresholds'] = cuts
    for tag in ('queue', 'transfer', 'spatial'):
        rows = label(ranked, (out if tag == 'spatial' else association)/tag, tag)
        report[tag] = summarize(rows, cuts, tag)
        if tag == 'spatial':
            report['gate'] = {m: sum(eligible(r['results'][m]) and r['k'] == r['results'][m]['count']
                                     for r in rows) for m in ('pixels', 'hidden')}
            if predictions is not None:
                predictions.extend(rows)
    report['phase'] = response_phase(association)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--switches', type=Path, default=Path('runs/switches'))
    p.add_argument('--association', type=Path, default=Path('runs/association'))
    p.add_argument('--out', type=Path, default=Path('runs/motion'))
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    rows = []
    report = evaluate(args.switches, args.association, args.out, args.workers, rows)
    (args.out/'predictions.json').write_text(json.dumps(rows, allow_nan=False)+'\n')
    (args.out/'motion.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for k, stats in report['spatial'].items():
        print(k, stats['transformed'], 'false on decoys', stats['decoys']['false'])
