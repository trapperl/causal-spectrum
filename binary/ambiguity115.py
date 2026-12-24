"""After scoring, count independently variable labels hidden by occupied destinations."""
from collections import Counter
from hashlib import sha256
import json
from math import prod
from pathlib import Path

import numpy as np

import replay_repair115 as check
import scope_patches as patches


def _paths(seed, field, data):
    """Flat-index reference trajectories. No prediction graph or constraint search."""
    routes = [dest[field, check.SITES] for _, _, dest, _ in data]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=32, dtype='u1')
    states = np.empty((33, 2, 48*48), 'u1')
    states[0] = patches._scenes(seed, 114006, 1).ravel()
    for t, bit in enumerate(cmds):
        for j in (0, 1):
            states[t+1, j] = check._step(states[t, j:j+1], routes[bit ^ j])[0][0]
    return states


def audit(record):
    r = record['result']
    if (record['study'] != 115 or check._digest(r) != record['sha256']
            or check._digest(r['worlds']) != r['digest']
            or r['seed'] != (15400115 if r['pilot'] else 21500000)):
        raise ValueError('Expected the 115 study')
    witnesses = []
    for i, w in enumerate(r['worlds']):
        seed = r['seed']+i
        field = patches._field(seed+50000).ravel()
        data = [check._command(a, field, Counter(), seed, bit)
                for bit, a in enumerate(w['actions'])]
        actual = _paths(seed, field, data)
        if sha256(actual).hexdigest() != w['truth']:
            raise ValueError('Independent reference path mismatch')
        # Only change sites whose current AND alternate links are blocked
        # before any moves, on both commands. Such moves cannot interfere.
        blocked = np.logical_and.reduce([x[x.argmax(0), dest] == 1 for x, _, dest, _ in data])
        blocked[:, [a['site'] for a in w['actions'] if a['site'] is not None]] = False
        sites = np.flatnonzero(blocked[field, check.SITES] & (blocked.sum(0) > 1))
        if not len(sites):
            continue
        choices = blocked[:, sites]
        count = prod(map(int, choices.sum(0)))
        altered = field.copy()
        choices[field[sites], np.arange(len(sites))] = False
        altered[sites] = choices.argmax(0)
        for x, y, dest, _ in data:
            if not np.array_equal(check._step(x, dest[altered, check.SITES])[0], y):
                raise ValueError('Alternative changed a calibration observation')
        different = (_paths(seed, altered, data) != actual).sum(2)
        witnesses.append(dict(seed=seed, sites=len(sites), assignments=str(count),
                              changed_at_step_one=different[1].tolist(),
                              changed_across_path=different.sum(0).tolist()))
    return dict(pilot=r['pilot'], paths_checked=2*len(r['worlds']), witnesses=witnesses)


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]/'results/115-repair'
    print(json.dumps([audit(json.loads((root/name).read_bytes()))
                      for name in ('pilot.json', 'summary.json')], sort_keys=True))
