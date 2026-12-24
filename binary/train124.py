"""Fit both timing rules to within-goal reward differences on prior worlds."""
import json

import numpy as np

import collect124 as source
import fork123
import shared_run
import trace124 as timing


FOLDER = source.FOLDER
STEPS = tuple(timing.steps(32))
TARGETS = ('one', 'two')


def _moments(w):
    """Use sum over i<j of pairwise products without enumerating the pairs."""
    pieces = []
    for g in w['goals']:
        d, error = g['depth'], g['error']
        rows = g['branches']
        if (d not in (24, 32) or [r[0] for r in rows] != list(STEPS)
                or any(not (0 <= a <= 65535 and 1 <= b <= 8) for a, b in g['trace'])):
            raise ValueError('Invalid training grid')
        x = np.array([timing.features(g['trace'], error, d, t) for t in STEPS], dtype=np.int64)
        y = np.array([[fork123.reward(error, r[j]) for j in (3, 5)] for r in rows], dtype=np.int64)
        if np.abs(x).max() > 8 or np.abs(y).max() > 6912:
            raise ValueError('Out of bounds')
        z = np.column_stack((x, y))
        pieces.append(len(x)*(x.T@z)-np.outer(x.sum(0), z.sum(0)))
    return sum(pieces)


def _solve(moments):
    return {k: timing.fit(moments[:, :-2], moments[:, j-2]) for j, k in enumerate(TARGETS)}


def _fixed(worlds):
    totals = [sum(fork123.reward(g['error'], g['branches'][j][5])
                  for w in worlds for g in w['goals']) for j in range(len(STEPS))]
    return {str(d): max(timing.steps(d), key=lambda t: totals[t-4]) for d in (8, 16, 24, 32)}


def _validation(worlds, parts, total):
    """Omit both goals of the held world. No validation result selects a parameter."""
    totals = {k: dict(hits=0, error=0) for k in ('log', 'one', 'same', 'two', 'fixed')}
    for i, world in enumerate(worlds):
        fit = _solve(total-parts[i])
        fixed = _fixed(worlds[:i]+worlds[i+1:])
        for g in world['goals']:
            d = g['depth']
            choice = {k: timing.choose(fit[k], g['trace'], g['error'], d) for k in TARGETS}
            choice.update(same=choice['two'], fixed=fixed[str(d)])
            errors = {'log': g['error']}
            for k, t in choice.items():
                row = g['branches'][t-4]
                errors[k] = min(g['error'], row[3 if k in ('same', 'one') else 5])
            for name, error in errors.items():
                totals[name]['hits'] += int(error == 0)
                totals[name]['error'] += error
    return totals


def train(data):
    worlds = data['worlds']
    if (data['sources'] != source.training.SOURCES or data['pairs'] != source.PAIRS
            or data['excluded'] != list(source.training.HOLDOUT) or len(worlds) != 59
            or len({w['seed'] for w in worlds}) != 59
            or any(w['group'] in data['excluded'] for w in worlds)
            or sum(len(w['goals']) for w in worlds) != 84):
        raise ValueError('Wrong training split')
    parts = [_moments(w) for w in worlds]
    total = sum(parts)
    return dict(source=shared_run.digest(data), worlds=len(worlds), goals=84, comparisons=84*120,
                columns=list(timing.NAMES), ridge=timing.RIDGE, scale=timing.SCALE,
                weights=_solve(total), fixed=_fixed(worlds),
                held_world=_validation(worlds, parts, total))


if __name__ == '__main__':
    print(shared_run.encode(train(json.loads((FOLDER/'training.json').read_bytes()))).decode())
