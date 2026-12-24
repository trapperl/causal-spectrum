"""Independent 118 audit. Reconstruct support and trace flips from a true map.

Use flat target counts for every measured response and the reference paths.
No calls to the learner, planner, binary eliminator or prediction graph.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np

import replay116 as replay


SITES = replay.SITES


def _constraints(action, data):
    x, y, dest, _ = data
    panel = x.argmax(0)
    keys = dest+panel*x.shape[1]
    # At a free destination 1 means exactly one proposal, 0 excludes one.
    # Initially occupied cells have no incoming constraint.
    rule = np.where(x == 0, y.astype(np.int8), -1).ravel()
    left = y[panel, SITES] == 0
    viable = (rule[keys] == 1) == left
    if action['site'] is not None:
        viable[:, action['site']] &= np.array([v == action['answer'] for v in action['truth']])
    return viable, keys, rule


def _fits(rule, lower, upper):
    """Can an integer in the given interval satisfy this cell's condition?"""
    return ((rule == -1) | ((rule == 1) & (lower <= 1) & (upper >= 1))
            | ((rule == 0) & ((lower == 0) | (upper >= 2))))


def _prune(allowed, constraints):
    """Test each label both as a sender and as an absent proposal.

    Since a single origin has distinct displacements, each target sees
    at most one possible proposal per origin. Its local count ranges
    through every integer from forced to possible before testing that cell.
    """
    while allowed.any(0).all():
        before = int(allowed.sum())
        for keys, rule in constraints:
            optional = allowed.sum(0) > 1
            lo = np.bincount(keys[allowed & ~optional], minlength=len(rule))
            hi = np.bincount(keys[allowed], minlength=len(rule))
            if not _fits(rule, lo, hi).all():
                return None
            # An optional origin contributes zero to the lower count.
            # Force it on and off independently, keeping supported choices.
            take = _fits(rule[keys], lo[keys]+optional, hi[keys])
            skip = _fits(rule[keys], lo[keys], hi[keys]-1)
            must = allowed & optional & ~skip
            if (must.sum(0) > 1).any():
                return None
            allowed &= take & (must | ~must.any(0))
        if allowed.sum() == before:
            return allowed
    return None


def _options(field, w, data):
    """Independently test all six bijections between the observed triples."""
    for a in w['actions']:
        known = set(map(tuple, a['known']))
        if a['answer'] is not None:
            known.add(tuple(a['answer']))
        if known != set(map(tuple, a['truth'])):
            raise ValueError('Incomplete direction set')
    (a, u, p), (b, v, q) = [_constraints(act, d) for act, d in zip(w['actions'], data, strict=True)]
    survivors = []
    for order in permutations(range(3)):
        aligned = list(order)
        keep = _prune(a & b[aligned], [(u, p), (v[aligned], q)])
        if keep is not None:
            survivors.append((aligned, keep))
    if len(survivors) != 1 or survivors[0][0] != [0, 1, 2]:
        raise ValueError('Expected unique true correspondence')
    allowed = survivors[0][1]
    if not allowed[field, SITES].all() or allowed.sum(0).max() > 2:
        raise ValueError('Invalid binary support')
    left, right = [sorted(range(3), key=lambda i: action['truth'][i]) for action in w['actions']]
    if w['order'] != [right.index(j) for j in left]:
        raise ValueError('Misaligned labels')
    ordered = allowed[left]
    encoded = np.frombuffer(bytes.fromhex(w['options']), dtype='u1')
    if not np.array_equal(encoded, 3*ordered.argmax(0)+2-ordered[::-1].argmax(0)):
        raise ValueError('Incorrect recovered choices')
    allowed[field, SITES] = False
    return allowed


def _trace(groups, targets, x, y=None):
    """Preserve a panel by flipping free components relative to the truth.

    A single varying sender at an empty destination must retain its
    proposal. A pair can only flip together. Count fixed senders as well
    when checking fan-in. With y given, also preserve all departures.
    """
    owners = {i: j for j, part in enumerate(groups) for i in part}
    graph = [set() for _ in groups]
    fixed, anchors, senders = defaultdict(int), set(), defaultdict(list)
    filled = None if y is None else (x == 0) & (y == 1)
    for i in np.flatnonzero(x == 1).tolist():
        a, b = targets[i]
        if i not in owners:
            fixed[a] += 1
            continue
        j = owners[i]
        if filled is not None and filled[a] != filled[b]:
            anchors.add(j)
        for k in (a, b):
            if x[k] == 0:
                senders[k].append(j)
    for k, members in senders.items():
        if len(members)+fixed[k] > 2:
            raise ValueError('Unsupported fan-in with a variable sender')
        if len(members) == 1:
            anchors.add(members[0])
        else:
            a, b = members
            graph[a].add(b)
            graph[b].add(a)
    seen, parts = set(), []
    for i in range(len(groups)):
        if i in seen:
            continue
        seen.add(i)
        component = [i]
        for j in component:
            for other in graph[j]:
                if other not in seen:
                    component.append(other)
                    seen.add(other)
        if anchors.isdisjoint(component):
            parts.append(tuple(sorted(s for j in component for s in groups[j])))
    return tuple(sorted(parts))


def _sites(groups):
    return {i for part in groups for i in part}


def _summary(groups):
    return dict(bits=len(groups), sites=sum(map(len, groups)), digest=replay.check._digest(groups))


def _initial(field, w, data):
    options = _options(field, w, data)
    slots = np.flatnonzero(options.any(0))
    groups = tuple((i,) for i in slots.tolist())
    other = field.copy()
    other[slots] = options[:, slots].argmax(0)
    targets = []
    for x, y, dest, _ in data:
        t = np.stack((dest[field, SITES], dest[other, SITES]), axis=1).tolist()
        targets.append(t)
        for before, after in zip(x, y, strict=True):
            groups = _trace(groups, t, before, after)
    if any(w['initial'][k] != v for k, v in _summary(groups).items()):
        raise ValueError('Calibration components disagree')
    return groups, targets, options


def _panel(field, data, probe):
    x = replay._mask(probe['x'])
    if probe['bit'] not in (0, 1) or int(x.sum()) != probe['grains'] or not x.any():
        raise ValueError('Invalid probe')
    return replay._transition(field, data[probe['bit']][2], x[None], probe['xy'])


def _arm(name, arm, field, data, initial, targets, options):
    panels = [_panel(field, data, p) for p in arm['panels']]
    if len(panels) > 2:
        raise ValueError('Too many probes')
    groups = projected = initial
    forecast, placed = [], set()
    for p, (x, y, _, _) in zip(arm['panels'], panels, strict=True):
        t = targets[p['bit']]
        projected = _trace(projected, t, x[0])
        forecast.append([len(projected), sum(map(len, projected))])
        groups = _trace(groups, t, x[0], y[0])
        placed.update(np.flatnonzero(x[0]).tolist())
    if name in ('joint', 'random') and arm['predicted'] != forecast:
        raise ValueError('Arrival certificate disagrees')
    remaining = _sites(groups)
    if (any(arm[k] != v for k, v in _summary(groups).items())
            or set(np.flatnonzero(replay._mask(arm['open']))) != remaining):
        raise ValueError('Final ambiguity disagrees')
    if remaining:
        keep = np.zeros(field.size, bool)
        keep[list(remaining)] = True
        replay._verify_flips(options & keep, field, data+panels)
    touched = sum(not placed.isdisjoint(g) for g in initial)
    grains = sum(p['grains'] for p in arm['panels'])
    if len(initial)-len(groups) > touched:
        raise ValueError('Recovered unobserved independent choices')
    minimal = bool(initial) and not groups and grains == len(initial)
    return dict(boards=len(panels), grains=grains, touched=touched,
                bits=len(groups), sites=len(remaining), complete=int(not groups),
                arrival_complete=int(not projected), minimal=int(minimal))


def _matched(arms, initial):
    def profile(panels):
        return ([(p['bit'], p['grains']) for p in panels],
                sorted(i for p in panels for i in np.flatnonzero(replay._mask(p['x'])).tolist()))
    joint, random = (profile(arms[k]['panels']) for k in ('joint', 'random'))
    if joint != random:
        raise ValueError('Unmatched board costs, commands or representatives')
    chosen = set(joint[1])
    if len(joint[1]) != len(initial) or any(len(chosen.intersection(g)) != 1 for g in initial):
        raise ValueError('Expected one selected origin per initial group')


def _calibration(field, action, seed, bit):
    data = replay._calibration(field, action)
    x, y = data[:2]
    route, *flags = replay.check._decode(x, y, tuple(map(tuple, action['known'])))
    error = replay.check._step(x, route)[0] != y
    expected = None
    if error.any() and action['source_site'] is None:
        expected = replay.check._queries(seed, bit, *flags, error.any(0))[0]
    if int(error.sum()) != action['before'] or expected != action['site']:
        raise ValueError('Calibration alarm or isolated probe selection mismatch')
    return data


def _world(seed, w, methods):
    field = replay.patches._field(seed+50000).ravel()
    if w['group'] == 'shuffled':
        field = np.random.default_rng([seed, 117002]).permutation(field)
    if len(w['actions']) != 2 or set(methods) != set(w['arms']):
        raise ValueError('Missing actions or policies')
    data = [_calibration(field, act, seed, bit) for bit, act in enumerate(w['actions'])]
    if sha256(replay.ambiguity115._paths(seed, field, data)).hexdigest() != w['truth']:
        raise ValueError('Reference paths disagree')
    if w['status'] != 'ready':
        for arm in w['arms'].values():
            for p in arm['panels']:
                _panel(field, data, p)
        return None
    if w['arms']['first']['panels'] != w['arms']['joint']['panels'][:1]:
        raise ValueError('First probe mismatch')
    initial, targets, options = _initial(field, w, data)
    if 'random' in methods:
        _matched(w['arms'], initial)
    arms = {k: _arm(k, a, field, data, initial, targets, options) for k, a in w['arms'].items()}
    return dict(bits=len(initial), sites=len(_sites(initial)),
                multiple=sum(len(c) > 1 for c in initial), arms=arms)


def audit(record):
    r = record['result']
    if (record['study'] != 118 or r['seed'] != (15400118 if r['pilot'] else 21800000)
            or replay.check._digest(r) != record['sha256']
            or replay.check._digest(r['worlds']) != r['digest']
            or not r['worlds'] or not r['methods']):
        raise ValueError('Expected intact study 118')
    totals = {}
    for i, w in enumerate(r['worlds']):
        row = _world(r['seed']+i, w, r['methods'])
        g = totals.setdefault(w['group'], dict(worlds=0, unsupported=0, bits=0,
                                                sites=0, multiple=0, methods={}))
        g['worlds'] += 1
        if row is None:
            g['unsupported'] += 1
            continue
        for key in ('bits', 'sites', 'multiple'):
            g[key] += row[key]
        for name, arm in row['arms'].items():
            scores = g['methods'].setdefault(name, {})
            for k, v in arm.items():
                scores[k] = scores.get(k, 0)+v
    return dict(pilot=r['pilot'], paths_checked=2*len(r['worlds']), groups=totals)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'results/118-pair'
    print(json.dumps([audit(json.loads((root/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
