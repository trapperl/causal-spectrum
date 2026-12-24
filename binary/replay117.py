"""117 independent post-score check with true-relative flip indicators.

Start with the blocked family of shared maps. Trace its free components
through two measurements, including all non-singleton groups and isolates.
No prediction graph, planner, binary solver or elimination code is run.
"""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import dimensions116 as dimensions
import replay116 as replay


def _sites(groups):
    return {i for group in groups for i in group}


def trace(groups, targets, x, y=None):
    """Group indicators say which components flip relative to the truth.

    To preserve empty-cell arrivals, lone senders cannot flip. Pairs must
    flip together. Two senders in the same component already agree. With
    the response available, keep departures unchanged as well. All grains
    must be at free sites and empty destinations must have fan-in <= 2.
    """
    group_of = {i: j for j, g in enumerate(groups) for i in g}
    neighbors = [set() for _ in groups]
    pinned = set()
    senders = defaultdict(list)
    if y is not None:
        filled = (x == 0) & (y == 1)
    for i in np.flatnonzero(x).tolist():
        if i not in group_of:
            raise ValueError('Expected a free origin')
        u = group_of[i]
        a, b = targets[i]
        if y is not None and filled[a] != filled[b]:
            pinned.add(u)
        for k in (a, b):
            if x[k] == 0:
                senders[k].append(u)
    for sources in senders.values():
        if len(sources) == 1:
            pinned.add(sources[0])
        elif len(sources) == 2:
            a, b = sources
            neighbors[a].add(b)
            neighbors[b].add(a)
        else:
            raise ValueError('Triple collision outside binary audit')

    seen, free = set(), []
    for j in range(len(groups)):
        if j in seen:
            continue
        component, stack = set(), [j]
        while stack:
            u = stack.pop()
            if u not in component:
                component.add(u)
                stack.extend(neighbors[u])
        seen.update(component)
        if component.isdisjoint(pinned):
            free.append(tuple(sorted(i for u in component for i in groups[u])))
    return tuple(sorted(free))


def _initial(field, actions, data):
    """An origin must allow both labels on every calibration measurement."""
    blocked = np.logical_and.reduce([replay._blocked(x, dest) for x, _, dest, _ in data])
    blocked[:, [a['site'] for a in actions if a['site'] is not None]] = False
    options = blocked & blocked[field, replay.SITES]
    options[field, replay.SITES] = False
    sites = replay._verify_flips(options, field, data)
    if (options.sum(0) > 1).any():
        raise ValueError('Expected a single alternative per free site')
    return tuple((i,) for i in np.flatnonzero(sites).tolist()), options


def _step(field, data, probe):
    if probe is None:
        return None
    x = replay._mask(probe['x'])
    if probe['bit'] not in (0, 1) or not x.any() or x.sum() != probe['grains']:
        raise ValueError('Invalid observation specification')
    dest = data[probe['bit']][2]
    return replay._transition(field, dest, x[None], probe['xy'])


def _advance(groups, probe, panel, field, options, first=False):
    if panel is None:
        return groups
    x, y, dest = panel[0][0], panel[1][0], panel[2]
    targets = {i: (dest[field[i], i], dest[options[:, i].argmax(), i])
               for i in np.flatnonzero(x).tolist()}
    possible = trace(groups, targets, x)
    if (probe['gain'] != len(groups)-len(possible)
            or probe['guarantee'] != len(_sites(groups))-len(_sites(possible))):
        raise ValueError('Pre-observation certificate mismatch')
    actual = trace(groups, targets, x, y)
    if first:
        # Cross-check the first board against the previous single-board audit.
        endpoints = dict.fromkeys(_sites(groups))
        endpoints.update(targets)
        free, sizes = dimensions.components(endpoints, x, y)
        if _sites(actual) != free or sorted(map(len, actual)) != sorted(sizes):
            raise ValueError('First-board count mismatch')
    return actual


def _world(seed, w, methods):
    field = replay.patches._field(seed+50000).ravel()
    if w['group'] == 'shuffled':
        field = np.random.default_rng([seed, 117002]).permutation(field)
    if (len(w['actions']) != 2 or w['probes']['prior'] is not None
            or any(set(w[k]) != set(methods) for k in ('probes', 'bits', 'open', 'components'))):
        raise ValueError('Invalid panel or policy list')
    data = [replay._calibration(field, a) for a in w['actions']]
    if sha256(replay.ambiguity115._paths(seed, field, data)).hexdigest() != w['truth']:
        raise ValueError('Reference paths disagree')
    first = _step(field, data, w['first'])
    second = {name: _step(field, data, w['probes'][name]) for name in methods}
    if w['status'] != 'ready':
        return None
    initial, options = _initial(field, w['actions'], data)
    if len(initial) != w['binary']:
        raise ValueError('Initial choice count mismatch')
    before = _advance(initial, w['first'], first, field, options, first=True)
    open_sites = _sites(before)
    outcomes = {}
    for name in methods:
        probe = w['probes'][name]
        panel = second[name]
        after = _advance(before, probe, panel, field, options)
        remaining = _sites(after)
        if (w['bits'][name] != len(after)
                or w['components'][name] != replay.check._digest(after)
                or set(np.flatnonzero(replay._mask(w['open'][name]))) != remaining):
            raise ValueError('Free components disagree')
        # As an additional check, flip the union of surviving free
        # components and replay the entire observation history.
        if remaining:
            keep = np.zeros(field.size, bool)
            keep[list(remaining)] = True
            replay._verify_flips(options & keep, field,
                                 data+[p for p in (first, panel) if p is not None])
        placed = set() if panel is None else set(np.flatnonzero(panel[0]))
        touched = sum(not placed.isdisjoint(g) for g in before)
        if len(before)-len(after) > touched:
            raise ValueError('Resolved more dimensions than observed')
        outcomes[name] = dict(boards=int(panel is not None), grains=len(placed),
                              touched=touched, rank_gain=0 if probe is None else probe['gain'],
                              guaranteed=0 if probe is None else probe['guarantee'],
                              bits=len(after), sites=len(remaining),
                              indirect=len(open_sites-remaining-placed),
                              minimal=int(bool(before) and not after and len(placed) == len(before)))
    return dict(initial=len(initial), groups=len(before), sites=len(open_sites),
                multiple=sum(len(g) > 1 for g in before), methods=outcomes)


def audit(record):
    r = record['result']
    if (record['study'] != 117 or r['seed'] != (15400117 if r['pilot'] else 21700000)
            or replay.check._digest(r) != record['sha256']
            or replay.check._digest(r['worlds']) != r['digest']
            or not r['worlds'] or 'prior' not in r['methods']):
        raise ValueError('Expected intact study 117')
    groups = {}
    for i, w in enumerate(r['worlds']):
        row = _world(r['seed']+i, w, r['methods'])
        g = groups.setdefault(w['group'], dict(worlds=0, unsupported=0, initial=0,
                                              groups=0, sites=0, multiple=0, methods={}))
        g['worlds'] += 1
        if row is None:
            g['unsupported'] += 1
            continue
        for k in ('initial', 'groups', 'sites', 'multiple'):
            g[k] += row[k]
        for name, result in row['methods'].items():
            totals = g['methods'].setdefault(name, {})
            for k, v in result.items():
                totals[k] = totals.get(k, 0)+v
    return dict(pilot=r['pilot'], paths_checked=2*len(r['worlds']), groups=groups)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'results/117-groups'
    print(json.dumps([audit(json.loads((root/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
