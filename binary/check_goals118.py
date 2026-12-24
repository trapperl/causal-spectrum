"""Independent 118 goal audit using flat destination counts.

Check all actual endpoints, chosen-word outcomes and uniform success rates.
For imperfect learned tables their exact error sizes require the main replay.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import replay_repair115 as flat
import scope_patches as patches


METHODS = ('joint', 'prior')


def _endpoints(start, routes):
    """Advance all complete words by bit position, without a prefix tree."""
    ids = np.arange(256)
    boards = np.repeat(start.reshape(1, -1), len(ids), axis=0)
    for mask in (128, 64, 32, 16, 8, 4, 2, 1):
        for bit in (0, 1):
            use = ((ids & mask) != 0) == bit
            boards[use] = flat._step(boards[use], routes[bit])[0]
    return boards


def _world(seed, w):
    challenge = w['challenge']
    start = patches._scenes(seed, 118101, 1)[0]
    field = patches._field(seed+50000).ravel()
    if w['group'] == 'shuffled':
        field = np.random.default_rng([seed, 117002]).permutation(field)
    routes = [flat._addresses(a['truth'])[field, flat.SITES] for a in w['actions']]
    endpoints = _endpoints(start, routes)
    requested = np.random.default_rng([seed, 118102]).integers(256, size=4).tolist()
    if (sha256(start).hexdigest() != challenge['start']
            or sha256(endpoints).hexdigest() != challenge['truth']
            or requested != challenge['requested']):
        raise ValueError('Reference or requested program mismatch')

    # Group by byte identity. Different programs can reach the same goal.
    classes = {}
    for word, board in enumerate(endpoints):
        classes.setdefault(board.tobytes(), []).append(word)
    goals = [classes[endpoints[i].tobytes()] for i in requested]
    multiplicities = list(map(len, goals))
    if challenge['matches'] != multiplicities:
        raise ValueError('Incorrect uniform baseline')
    scores = {}
    for name in METHODS:
        score = challenge['scores'][name]
        chosen = score['chosen']
        if len(chosen) != 4 or any(type(i) is not int or not 0 <= i < 256 for i in chosen):
            raise ValueError('Invalid command word')
        hits = sum(word in alternatives for word, alternatives in zip(chosen, goals, strict=True))
        correct = sum(i == j for i, j in zip(chosen, requested, strict=True))
        exact = score['prediction'] == challenge['truth']
        if (hits != score['exact_goals'] or correct != score['exact_programs']
                or exact != (score['exact_endpoints'] == 256)
                or exact != (score['worst_error'] == 0)
                or (exact and chosen != [a[0] for a in goals])):
            raise ValueError('Reported action success or table identity mismatch')
        scores[name] = dict(exact_goals=hits, exact_programs=correct, exact_tables=int(exact))
    return dict(scores=scores, matches=sum(multiplicities),
                ambiguous_goals=sum(m > 1 for m in multiplicities))


def _totals(rows):
    n = len(rows)
    totals = {name: {k: sum(row['scores'][name][k] for row in rows)
                     for k in ('exact_goals', 'exact_programs', 'exact_tables')}
              for name in METHODS}
    return dict(worlds=n, endpoints=256*n, goals=4*n, scores=totals,
                ambiguous_goals=sum(row['ambiguous_goals'] for row in rows),
                random_rate=sum(row['matches'] for row in rows)/(4*n*256))


def audit(record):
    r = record['result']
    if (record['study'] != 118 or r['seed'] != (15400118 if r['pilot'] else 21800000)
            or flat._digest(r) != record['sha256'] or flat._digest(r['worlds']) != r['digest']
            or not r['worlds']):
        raise ValueError('Expected an intact 118 study')
    groups, all_rows = {}, []
    for i, w in enumerate(r['worlds']):
        result = _world(r['seed']+i, w)
        groups.setdefault(w['group'], []).append(result)
        all_rows.append(result)
    total = _totals(all_rows)
    declared = r['challenge']
    for k in ('worlds', 'endpoints', 'goals', 'ambiguous_goals', 'random_rate'):
        if total[k] != declared[k]:
            raise ValueError('Goal summary mismatch')
    for name in METHODS:
        expected = total['scores'][name]
        if any(declared['scores'][name][k] != v for k, v in expected.items()):
            raise ValueError('Goal policy totals mismatch')
    return dict(pilot=r['pilot'], groups={k: _totals(v) for k, v in groups.items()},
                total=total)


if __name__ == '__main__':
    folder = Path(__file__).resolve().parents[1]/'results/118-pair'
    print(json.dumps([audit(json.loads((folder/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
