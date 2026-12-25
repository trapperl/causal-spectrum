"""138. Score nested allocations on paired cohorts, with exact adoption checks."""
from hashlib import sha256

import numpy as np

from allocate137 import FAMILIES, N, QUOTAS
from assess137 import SCALE
from study130 import paired
from study138 import RULES

ARMS = RULES+('random', 'oracle')
PRIMARY = ('direct_fit', 'learned', 'disagreement')


def totals(rows):
    """Return quarter-error and perfect counts by cohort, quota and policy."""
    errors = np.stack([r['errors'] for r in rows])
    use = np.stack([r['use'] for r in rows])
    k = np.array(QUOTAS)
    if (errors.shape != (len(rows), N, 2) or errors.dtype != np.int64
            or errors.min() < 0 or errors.max() > 9216
            or use.shape != (len(rows), len(k), len(RULES), N) or use.dtype != bool
            or (use.sum(-1) != k[:, None]).any() or (use[:, :-1] & ~use[:, 1:]).any()):
        raise ValueError('Invalid errors or allocation')
    four, five = errors[..., 0], errors[..., 1]
    actual = np.where(use, five[:, None, None], four[:, None, None])
    base = four.sum(1, keepdims=True)
    gain = four-five
    # Random includes each world with probability k/N. Hindsight must spend
    # the full quota, even when the largest remaining gains are negative.
    share, remainder = np.divmod(SCALE*k, N)
    if remainder.any():
        raise ValueError('Inexact scale for random allocation')
    random = SCALE*base-share*gain.sum(1, keepdims=True)
    best = np.sort(gain, axis=1)[:, ::-1].cumsum(1)[:, k-1]
    oracle = SCALE*(base-best)
    costs = np.concatenate((SCALE*actual.sum(-1), random[..., None], oracle[..., None]), axis=2)
    if (costs < oracle[..., None]).any():
        raise ValueError('Cost below the hindsight bound')
    return costs, (actual == 0).sum(-1)


def compare(costs, perfect, worlds):
    """One row per independent block. Pooled perfect counts include all quotas."""
    unit = SCALE*worlds

    def contrast(candidate, control):
        baseline = costs[:, ARMS.index(control)]
        stats = paired(baseline-costs[:, ARMS.index(candidate)])
        s, b = stats['total'], int(baseline.sum())
        return dict(saved=stats['gain']/unit, se=stats['se']/unit,
                    total=s, squares=stats['squares'], fraction=s/b if b else None,
                    clear=stats['supported'], adverse=stats['adverse'],
                    one_percent=b > 0 and 100*s >= b)

    return dict(blocks=len(costs), unit=unit,
                mean=dict(zip(ARMS, (costs.mean(0)/unit).tolist(), strict=True)),
                perfect=dict(zip(RULES, perfect.sum(0).tolist(), strict=True)),
                versus={name: contrast('augmented', name) for name in ARMS[1:-1]},
                joint_vs_direct=contrast('joint', 'direct'))


def report(costs, perfect, worlds):
    pooled = compare(costs.sum(1), perfect.sum(1), worlds*len(QUOTAS))
    quotas = {str(k): compare(costs[:, i], perfect[:, i], worlds) for i, k in enumerate(QUOTAS)}
    return dict(worlds=worlds*len(costs), pooled=pooled, quotas=quotas)


def summarize(streams, pilot):
    names = FAMILIES+('mixed',)
    if set(streams) != set(names) or any(len(streams[s]) != (2 if pilot else 128) for s in names):
        raise ValueError('Incomplete experiment')
    output, cubes = {}, {}
    for name in names:
        rows = streams[name]
        cubes[name] = totals(rows)
        output[name] = report(*cubes[name], N)
        output[name]['digest'] = sha256(b''.join(r['digest'] for r in rows)).hexdigest()

    # Keep every quota and all six corresponding family cohorts in one block.
    costs = sum(cubes[s][0] for s in FAMILIES)
    perfect = sum(cubes[s][1] for s in FAMILIES)
    within = report(costs, perfect, N*len(FAMILIES))
    decision = None
    if not pilot:
        checks = {}
        for name, group in [('within', within), ('mixed', output['mixed'])]:
            v = group['pooled']['versus']
            checks[name] = {'clear_'+s: v[s]['clear'] for s in PRIMARY}
            for s in ('learned', 'disagreement'):
                checks[name]['one_percent_'+s] = v[s]['one_percent']
        decision = dict(checks=checks, passed=all(all(c.values()) for c in checks.values()))
    return dict(streams=output, within=within['pooled'], within_quotas=within['quotas'],
                decision=decision)
