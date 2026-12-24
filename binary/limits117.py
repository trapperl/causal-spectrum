"""117 post-score. Lower-bound uncertainty even when departures are visible."""
import json
from pathlib import Path

import numpy as np

import replay117 as audit


def bound(seed, w):
    field = audit.replay.patches._field(seed+50000).ravel()
    if w['group'] == 'shuffled':
        field = np.random.default_rng([seed, 117002]).permutation(field)
    data = [audit.replay._calibration(field, a) for a in w['actions']]
    initial, options = audit._initial(field, w['actions'], data)
    panel = audit._step(field, data, w['first'])
    free = audit._advance(initial, w['first'], panel, field, options, first=True)
    if audit.replay.check._digest(free) != w['components']['prior']:
        raise ValueError('Unexpected initial components')
    # Only singleton free components can be flipped at one origin alone.
    single = np.zeros(len(field), bool)
    single[[c[0] for c in free if len(c) == 1]] = True
    packs = [audit.replay._packing(options & single, field, dest)
             for _, _, dest, _ in data]
    if min(packs) > w['bits']['planned']:
        raise ValueError('Bound exceeds recorded residual')
    return dict(seed=seed, lower=min(packs), commands=packs, remaining=w['bits']['planned'])


def audit_limits(record):
    r = record['result']
    if (record['study'] != 117 or audit.replay.check._digest(r) != record['sha256']
            or audit.replay.check._digest(r['worlds']) != r['digest']):
        raise ValueError('Expected intact 117 study')
    result = {}
    for i, w in enumerate(r['worlds']):
        if w['search']:
            result.setdefault(w['group'], []).append(bound(r['seed']+i, w))
    return result


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/117-groups/summary.json'
    print(json.dumps(audit_limits(json.loads(path.read_bytes())), sort_keys=True))

