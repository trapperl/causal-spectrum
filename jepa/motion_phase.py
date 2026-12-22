"""Recover unsigned response offsets in old memory panels, separate from image turns."""
import argparse
import json
from pathlib import Path

import numpy as np

from .assoc_experiment import arrays, correct, load, tally
from .assoc_match import eligible, match, rank
from .train import SEEDS


def offsets(old, a, new, b, m):
    """Align the new moment to each old basis using the convention in assoc_match.

    The sign of a phase difference depends on the choice of handedness. At
    order m only its absolute value in [0, 180/m] degrees is identifiable.
    """
    if not 3 <= m <= 16:
        raise ValueError('Order outside stored range')
    cross = new.T @ old
    p = np.clip(np.sum(cross**2, axis=(1, 2))/2, 0., 1.)
    u, s, vt = np.linalg.svd(cross)
    q = u @ vt
    z = q[:, 0, 0] + 1j*q[:, 0, 1]
    aligned = np.where(np.linalg.det(q) < 0., np.conj(b), b) * z**m
    product = a * aligned.conj()
    phase = p * product.real
    phase[s[:, -1] < 1.e-12] = 0.
    magnitude = p * np.abs(a) * abs(b)
    degrees = np.degrees(np.abs(np.angle(product))) / m
    # The maximum over a free phase equals magnitude for resolved planes.
    degrees[(s[:, -1] < 1.e-12) | (np.abs(product) < 1.e-12)] = np.nan
    return phase, magnitude, degrees


def measure(store, queries, i, m):
    if not 3 <= m <= 16:
        n = len(store['tokens'])
        return np.zeros(n), np.zeros(n), np.full(n, np.nan)
    return offsets(store['basis'], store['moments'][:, m-3],
                   queries['basis'][i], queries['moments'][i, m-3], m)


def predictions(folder, seed):
    store = arrays(folder/f'{seed}-store.npz')
    queries = arrays(folder/f'{seed}-queries.npz')
    results = []
    for i, k in enumerate(queries['count']):
        phase, magnitude, degrees = measure(store, queries, i, int(k))
        rankings = dict(phase=rank(store['tokens'], phase),
                        magnitude=rank(store['tokens'], magnitude))
        results.append(dict(count=int(k), strength=float(queries['strength'][i]),
                            rankings=rankings, degrees=degrees, scores=magnitude))
    return store, queries, results


def summary(degrees, expected):
    valid = np.asarray(degrees)[np.isfinite(degrees)]
    result = dict(n=len(degrees), resolved=len(valid))
    if len(valid):
        err = abs(valid - expected)
        result.update(median_degrees=float(np.median(valid)), mae_degrees=float(err.mean()),
                      median_error_degrees=float(np.median(err)),
                      p90_error_degrees=float(np.quantile(err, .9)))
    return result


def evaluate(folder):
    cuts = load(folder/'thresholds.json')['thresholds']
    predictions_by_seed = {s: predictions(folder/'queue', s) for s in SEEDS}
    groups = {'return': [], 'rotated': []}
    for seed, (store, queries, results) in predictions_by_seed.items():
        truth = arrays(folder/'queue'/f'{seed}-truth.npz')
        for i, r in enumerate(results):
            kind = str(truth['kind'][i])
            if kind not in groups:
                continue
            target, m = str(truth['target'][i]), int(truth['count'][i])
            if m != 8:
                raise ValueError('Expected the archived eight-group test')
            # Use the known target only for the angle diagnostic. The original
            # anonymous retrieval above has already ranked the entire bank.
            views = np.flatnonzero(store['tokens'] == target)
            if r['count'] == m:
                scores, angles = r['scores'], r['degrees']
            else:
                _, scores, angles = measure(store, queries, i, m)
            best = views[np.argmax(scores[views])]
            groups[kind].append(dict(kind=kind, target=target, truth=m,
                                     result=r, offset=angles[best]))
    report = {}
    for kind, rows in groups.items():
        expected = 0. if kind == 'return' else 11.25
        inferred = [e for e in rows if eligible(e['result']) and e['result']['count'] == e['truth']]
        linked = [e for e in rows if correct(e, match(e['result'], 'magnitude', cuts['magnitude']))]
        report[kind] = dict(
            expected_degrees=expected,
            phase=tally(rows, 'phase', cuts['phase']),
            magnitude=tally(rows, 'magnitude', cuts['magnitude']),
            known_target_and_order=summary([e['offset'] for e in rows], expected),
            known_target_correct_inferred_order=summary([e['offset'] for e in inferred], expected),
            correctly_linked_magnitude=summary([e['offset'] for e in linked], expected))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--association', type=Path, default=Path('runs/association'))
    print(json.dumps(evaluate(parser.parse_args().association), indent=2, allow_nan=False))
