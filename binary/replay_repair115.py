"""Post-score target checks for 115. No fitted map, graph runtime or repair solver.

Reuse the layout and panel generators. Independently decode the initial map,
simulate by flat target counts, and look for invisible changes of one material.
The latter diagnostic permits arbitrary label maps with shared classes.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import scope_patches as patches
import scope_questions as questions


N = 48
SITES = np.arange(N*N)
Y, X = divmod(SITES, N)


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _addresses(offsets):
    return np.stack([N*((Y+dy) % N)+(X+dx) % N for dy, dx in offsets])


def _step(x, route):
    """Each row is a flattened board. Count even proposals at occupied sites."""
    after = x.copy()
    counts = np.zeros_like(x, dtype=int)
    for row, before in enumerate(x):
        grains = np.flatnonzero(before == 1)
        targets = route[grains]
        counts[row] = np.bincount(targets, minlength=N*N)
        moves = (before[targets] == 0) & (counts[row, targets] == 1)
        after[row, grains[moves]] = 0
        after[row, targets[moves]] = 1
    return after, counts


def _decode(x, y, known):
    # A uniform offset is bijective. Its predicted departure and predicted
    # arrival at that offset are both 1 exactly when the target was empty.
    dest = _addresses(known or questions.WINDOW[:1])
    panel = x.argmax(0)
    departed = y[panel, SITES] == 0
    free = x[panel, dest] == 0
    filled = free & (y[panel, dest] == 1)
    costs = (departed != free) + filled.sum(0) + free - 2*filled
    accepted = ((costs == 0).sum(0) == 1) & bool(known)
    unexplained = departed & (~filled.any(0) | (not known))
    stationary = ~departed & (free.all(0) | (not known))
    return dest[costs.argmin(0), SITES], accepted, unexplained, stationary


def _queries(seed, bit, accepted, unexplained, stationary, residual):
    priority = next(mask for mask in (unexplained, stationary, ~accepted, residual) if mask.any())
    pool = np.flatnonzero(~accepted) if not accepted.all() else SITES
    return [int(np.flatnonzero(priority)[0]),
            int(np.random.default_rng([seed, 115010+bit]).integers(N*N)),
            int(np.random.default_rng([seed, 115020+bit]).choice(pool))]


def _invisible(x, counts, dest, field):
    # The old and new destinations differ. Removing a proposal is invisible
    # if blocked or the count remains >= 2. Adding one is invisible if
    # blocked or the count was already >= 2. Test each site on its one panel.
    panel = x.argmax(0)
    old = dest[field, SITES]
    remove = (x[panel, old] == 1) | (counts[panel, old] >= 3)
    add = (x[panel, dest] == 1) | (counts[panel, dest] >= 2)
    return (dest != old) & remove & add


def _command(a, field, counts, seed, bit):
    known = tuple(map(tuple, a['known']))
    truth = tuple(map(tuple, a['truth']))
    if len(set(truth)) != 3 or tuple(sorted(set(known))) != known or not set(known) <= set(truth):
        raise ValueError('Invalid displacement sets')
    x = questions.four_boards(known).reshape(4, -1)
    if not (x.sum(0) == 1).all():
        raise ValueError('Expected exactly one board per origin')
    dest = _addresses(truth)
    route = dest[field, SITES]
    y, incoming = _step(x, route)
    if sha256(x.tobytes()+y.tobytes()).hexdigest() != a['calibration']:
        raise ValueError('Target observations disagree')
    baseline, *masks = _decode(x, y, known)
    predicted, _ = _step(x, baseline)
    error = predicted != y
    errors = int(error.sum())
    if errors != a['before']:
        raise ValueError('Initial replay disagrees')
    spent = a['source_site'] is not None
    alarm = bool(errors) and not spent
    counts.update(commands=1, source_queries=int(spent), target_queries=int(alarm),
                  replay_mismatches=int(errors > 0), replay_cell_errors=errors)
    sites = _queries(seed, bit, *masks, error.any(0)) if alarm else [None]*3
    for name, site in zip(('', 'random_', 'rejected_'), sites, strict=True):
        if site != a[name+'site']:
            raise ValueError('Query trigger, budget or selection disagrees')
        answer = None
        if alarm:
            v, u = divmod(int(route[site]), N)
            answer = [int((v-Y[site]+N//2) % N-N//2), int((u-X[site]+N//2) % N-N//2)]
            counts[name+'novel'] += int(tuple(answer) not in known)
        if answer != a[name+'answer']:
            raise ValueError('Isolated observation disagrees')
    return x, y, dest, incoming


def audit(record):
    r = record['result']
    if (record['study'] != 115 or r['pilot'] or r['seed'] != 21500000
            or len(r['worlds']) != 144 or _digest(r) != record['sha256']
            or _digest(r['worlds']) != r['digest']):
        raise ValueError('Expected full 115 record')
    groups, witnesses = defaultdict(Counter), []
    for i, w in enumerate(r['worlds']):
        seed = r['seed']+i
        field = patches._field(seed+50000).ravel()
        counts = groups[w['group']]
        if len(w['actions']) != 2:
            raise ValueError('Expected two commands')
        data = [_command(a, field, counts, seed, bit) for bit, a in enumerate(w['actions'])]
        queried = [a['site'] for a in w['actions'] if a['site'] is not None]
        if not queried:
            continue
        flips = np.logical_and.reduce([_invisible(x, inc, dest, field) for x, _, dest, inc in data])
        flips[:, queried] = False
        n = int(flips.any(0).sum())
        counts.update(worlds_probed=1, worlds_with_flips=int(n > 0), flippable_sites=n)
        if n:
            # Check one counterexample per affected world by replaying every
            # panel directly. Active isolated answers are unchanged by exclusion.
            label, site = map(int, np.argwhere(flips)[0])
            other = field.copy()
            other[site] = label
            for x, y, dest, _ in data:
                if not np.array_equal(_step(x, dest[other, SITES])[0], y):
                    raise ValueError('Invalid flip witness')
            witnesses.append(dict(seed=seed, sites=n, site=site, original=int(field[site]),
                                  alternative=label))
    return dict(groups=dict(groups), witnesses=witnesses)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/115-repair/summary.json'
    print(json.dumps(audit(json.loads(path.read_bytes())), sort_keys=True))
