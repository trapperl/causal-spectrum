"""132. Paired forecasts and a conditional test of chooser/decoder identity."""
from itertools import permutations

import numpy as np

from study130 import paired
from world129 import GRAINS, HORIZON, N


NAMES = ('m1', 'm2', 'm3', 'm4', 'm5', 'table', 'pool')
SEEDS = NAMES[:5]
ARMS = tuple(a+'_'+b for a in NAMES for b in NAMES)+tuple(a+'_parity' for a in SEEDS)
FINAL = ('familiar', 'transfer')
BATCH, BATCHES = 32, 512
LINKS = 2*N*N
BOUNDS = dict(errors=HORIZON*N*N, first=N*N, last=N*N, link_errors=LINKS,
              new_links=GRAINS, command=1, global_pair=1, overlap=GRAINS)


def _combine(rows, worlds):
    if worlds < 2 or not rows:
        raise ValueError('Insufficient worlds')
    for row in rows:
        if set(row) != set(BOUNDS) or row['global_pair'].ndim != 1 or not len(row['global_pair']):
            raise ValueError('Missing or extra measurements')
        n = len(row['global_pair'])
        shapes = dict(global_pair=(n,), overlap=(n, 5, 5))
        for name, limit in BOUNDS.items():
            x = row[name]
            if (x.shape != shapes.get(name, (n, len(ARMS))) or x.dtype.kind not in 'biu'
                    or (x < 0).any() or (x > limit).any()):
                raise ValueError('Invalid per-world '+name)
    # Widen before any difference or reduction, especially for unsigned counts.
    data = {k: np.concatenate([r[k] for r in rows]).astype(np.int64) for k in BOUNDS}
    if len(data['errors']) != worlds or (data['new_links'] != GRAINS).any():
        raise ValueError('Incomplete study or unbalanced evidence')
    if (data['first']+data['last'] > data['errors']).any():
        raise ValueError('Inconsistent forecast errors')
    cmd = data['command'][:, :49].reshape(worlds, 7, 7)
    if (cmd != cmd[:, :, :1]).any():
        raise ValueError('Different commands within one question')
    overlap = data['overlap']
    choices = cmd[:, :5, 0]
    different = choices[:, :, None] != choices[:, None, :]
    if (not np.array_equal(overlap, overlap.swapaxes(1, 2))
            or (overlap.diagonal(axis1=1, axis2=2) != GRAINS).any()
            or overlap[different].any()):
        raise ValueError('Inconsistent measured direction overlap')
    return data


def relabeling(totals):
    """Hold each decoder label fixed across all worlds. Include the identity and ties.

    The one-sided tail assumes exchangeability of the five column labels relative
    to the rows under no matching effect. The design does not randomize the labels.
    """
    matched = int(totals.trace())
    costs = [sum(int(totals[i, j]) for i, j in enumerate(perm))
             for perm in permutations(range(5))]
    count = sum(cost <= matched for cost in costs)
    return dict(matched=matched, as_good=count, assignments=len(costs),
                ties=costs.count(matched), p=count/len(costs), supported=20*count <= len(costs))


def _paired(reference, candidate, scale=1):
    """One signed difference per world. Total and squares refer to the numerator."""
    r = paired(reference-candidate)
    denom = int(reference.sum())
    r.update(scale=scale, gain=r['gain']/scale, se=r['se']/scale,
             relative=r['total']/denom if denom else None)
    return r


def _comparisons(errors):
    # The first 49 entries cross all choosers (rows) with all completers (columns).
    matrix = errors[:, :49].reshape(-1, 7, 7)
    neural = matrix[:, :5, :5]
    own = neural.diagonal(axis1=1, axis2=2)
    diag = own.sum(1)
    others = neural.sum(1)-own  # Hold the decoder fixed, vary the chooser.
    table = matrix[:, 5, 5]
    by_seed = {}
    for i, name in enumerate(SEEDS):
        by_seed[name] = dict(own=float(own[:, i].mean()),
                             self_gain=_paired(others[:, i], 4*own[:, i], 4),
                             parity=_paired(errors[:, 49+i], own[:, i]),
                             table=_paired(table, own[:, i]))
    # Descriptive spread only. The five contrasts share worlds and models.
    seed_sd = dict(own=float(own.mean(0).std(ddof=1)))
    for key in ('self_gain', 'parity', 'table'):
        seed_sd[key] = float(np.std([row[key]['gain'] for row in by_seed.values()], ddof=1))

    pooled = dict(design=_paired(diag, matrix[:, 6, :5].sum(1), 5),
                  completion=_paired(diag, matrix[:, :5, 6].sum(1), 5),
                  both=_paired(diag, 5*matrix[:, 6, 6], 5))
    # Average the five 131 interactions *inside* each world before computing SE.
    tn = matrix[:, 5, :5].sum(1)
    nt = matrix[:, :5, 5].sum(1)
    interaction = _paired(tn+nt, diag+5*table, 5)
    del interaction['relative']  # Difference of two contrasts has no common baseline.
    crossed = dict(placement_with_table=_paired(5*table, nt, 5),
                   completion_on_table=_paired(5*table, tn, 5), interaction=interaction)
    return dict(self_gain=_paired(others.sum(1), 4*diag, 20),
                relabeling=relabeling(neural.sum(0)), by_seed=by_seed, seed_sd=seed_sd,
                pooled=pooled, crossed=crossed)


def _summarize(data):
    errors = data['errors']
    n = len(errors)
    metrics = {k: v for k, v in data.items() if v.ndim == 2}
    metrics.update(path=errors == 0, first_miss=data['first'] > 0, exact_map=data['link_errors'] == 0)
    totals = {k: x.sum(0).tolist() for k, x in metrics.items()}
    means = {k: x.mean(0).tolist() for k, x in metrics.items()}
    means['links'] = (1-data['link_errors'].mean(0)/LINKS).tolist()
    result = dict(worlds=n, totals=totals, means=means,
                  matrix=errors[:, :49].mean(0).reshape(7, 7).tolist(),
                  overlap_mean=data['overlap'].mean(0).tolist(),
                  identical_boards=(data['overlap'] == GRAINS).sum(0).tolist())
    if n >= 2:
        result.update(_comparisons(errors))
    return result


def summarize(rows, worlds):
    """All metrics follow ARMS. Use hidden groups only for post-score diagnostics."""
    data = _combine(rows, worlds)
    result = _summarize(data)
    result['arms'] = list(ARMS)
    result['groups'] = {}
    for group, flag in (('global', 1), ('regional', 0)):
        keep = data['global_pair'] == flag
        if keep.any():
            result['groups'][group] = _summarize({k: v[keep] for k, v in data.items()})
    return result


def decision(results):
    """Require the paired and relabeling checks on both streams. Other flags are secondary."""
    if set(results) != set(FINAL) or any(r['worlds'] != BATCH*BATCHES for r in results.values()):
        raise ValueError('Missing held-out worlds')
    checks = {s: {k: results[s][k]['supported'] for k in ('self_gain', 'relabeling')}
              for s in FINAL}
    return dict(passed=all(all(d.values()) for d in checks.values()), comparisons=checks,
                replication=all(r['by_seed'][a][k]['supported'] for r in results.values()
                                for a in SEEDS for k in ('parity', 'table')),
                pooling=all(r['pooled']['both']['supported'] for r in results.values()))
