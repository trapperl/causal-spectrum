"""116 post-score. Count exactly within the independent flip family.

This check never calls the planner, solver or elimination code. Its variables
say whether to CHANGE the true label. Thus every constraint on those changes
is homogeneous. A graph traversal suffices when fan-in is at most two.
"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import replay116 as replay


def components(options, x, y):
    """One binary flip at every key. Only these origins may hold grains."""
    senders = defaultdict(list)
    graph = {i: [] for i in options}
    anchored = set()
    filled = (x == 0) & (y == 1)
    for i in np.flatnonzero(x).tolist():
        a, b = options[i]
        # Changing a moving grain to a destination that did not fill (or
        # the converse) contradicts the observed state of the origin.
        if filled[a] != filled[b]:
            anchored.add(i)
        for k in (a, b):
            if x[k] == 0:
                senders[k].append(i)
    for sources in senders.values():
        if len(sources) > 2:
            return None
        if len(sources) == 1:
            anchored.add(sources[0])
        else:
            a, b = sources
            graph[a].append(b)
            graph[b].append(a)
    free, seen, sizes = set(), set(), []
    for i in graph:
        if i in seen:
            continue
        comp, stack = set(), [i]
        while stack:
            u = stack.pop()
            if u not in comp:
                comp.add(u)
                stack.extend(graph[u])
        seen.update(comp)
        if comp.isdisjoint(anchored):
            free.update(comp)
            sizes.append(len(comp))
    return free, sizes


def inspect(seed, w):
    info = w['inference']
    if info['status'] != 'ready' or info['binary'] != info['independent']:
        return None
    field = replay.patches._field(seed+50000).ravel()
    if w['group'] == 'scrambled':
        field = np.random.default_rng([seed, 116002]).permutation(field)
    data = [replay._calibration(field, a) for a in w['actions']]
    blocked = np.logical_and.reduce([replay._blocked(x, dest) for x, _, dest, _ in data])
    blocked[:, [a['site'] for a in w['actions'] if a['site'] is not None]] = False
    options = blocked & blocked[field, replay.SITES]
    options[field, replay.SITES] = False
    initial = set(np.flatnonzero(options.any(0)).tolist())
    if (initial != set(np.flatnonzero(replay._mask(w['open']['deduced'])))
            or len(initial) != info['binary'] or options.sum() != len(initial)):
        return None
    p = w['probes']['planned']
    if p is None:
        if initial:
            raise ValueError('Expected an observation')
        return dict(seed=seed, before=0, bits=0, sites=0, largest=0)
    x = replay._mask(p['x'])
    dest = data[p['bit']][2]
    _, y, _, _ = replay._transition(field, dest, x[None], p['xy'])
    endpoints = {i: (dest[field[i], i], dest[j, i]) for j, i in np.argwhere(options)}
    if not initial.issuperset(np.flatnonzero(x)):
        return None
    result = components(endpoints, x, y[0])
    if result is None:
        return None
    free, sizes = result
    if (free != set(np.flatnonzero(replay._mask(w['open']['planned'])))
            or len(initial)-len(sizes) != p['rank']):
        raise ValueError('Independent component count and learner disagree')
    return dict(seed=seed, before=len(initial), bits=len(sizes), sites=len(free),
                largest=max(sizes, default=0))


def audit(record):
    r = record['result']
    if (record['study'] != 116 or replay.check._digest(r) != record['sha256']
            or replay.check._digest(r['worlds']) != r['digest']):
        raise ValueError('Expected intact study 116')
    groups = defaultdict(list)
    for i, w in enumerate(r['worlds']):
        groups[w['group']].append(inspect(r['seed']+i, w))
    return dict(pilot=r['pilot'], groups=dict(groups))


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'results/116-observe'
    print(json.dumps([audit(json.loads((root/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))

