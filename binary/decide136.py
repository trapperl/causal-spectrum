"""136. Forecast-risk features from observations, before any private rollout."""
import numpy as np

import except135 as ex
import geometry135
import holdout136
import influence133
import table130 as table


def total(x):
    return x.sum(tuple(range(1, x.ndim)), dtype=np.int64)


def boundaries(sign, mask):
    """Counts of adjacent known signs and differing signs on the torus."""
    count = changes = 0
    for axis in (1, 2):
        seen = mask & np.roll(mask, 1, axis)
        count = count + total(seen)
        changes = changes + total(seen & (sign != np.roll(sign, 1, axis)))
    return count, changes


def candidates(k, x, model, reference=False):
    """Produce the original 134, count-only 135 and whole-board fallback maps."""
    w, m, info = ex.evidence(k, x)
    info.update(geometry135.statistics(w, m))
    q = table.infer(k, x, model)[0]
    old = q >= table.Q//2
    count = old.copy()
    keep = info['eligible']
    if keep.any():
        rate = table.rounded(table.Q*info['minority'][keep], info['pairs'][keep])
        prior = info['majority'][keep, None, None]
        count[keep] = ex._complete(k[keep], x[keep], table.lookup(k[keep], x[keep], model),
                                   w[keep], prior, rate)
    fallback = np.where(info['clustered'][:, None, None, None], old, count)
    maps = np.stack([old, count, fallback], axis=1)
    if not np.array_equal(maps & k[:, None], np.broadcast_to(x[:, None], maps.shape)):
        raise ValueError('Lost a measurement')
    if reference:
        import reference135
        decoded, ref = ex.complete(k, x, model, reference135.vote,
                                   reference135.geometry, reference135.vicinity)
        if (not np.array_equal(maps, decoded[:, [0, 1, 5]])
                or any(not np.array_equal(v, ref[name]) for name, v in info.items())):
            raise ValueError('Different from 135 reference controls')
    return maps, info, q, m


def public(k, x, result):
    _, info, q, m = result
    w, n = info['pairs'], info['minority']
    f = dict(pairs=w, minority=n, rate=4096*n//np.maximum(1, w),
             close=info['hits'], edges=info['edges'],
             concentration=8192*info['hits']//np.maximum(1, n*(n-1)),
             adjacent=boundaries(m, m)[0], clustered=info['clustered'].astype(int),
             vicinity=total(ex.vicinity(m)), uncertain=total(table.utility(q))//128)
    for j in (0, 1):
        pairs, changes = boundaries(x[..., j], k[..., j])
        f['known'+str(j)] = total(k[..., j])
        f['rough'+str(j)] = 4096*changes//np.maximum(pairs, 1)
    return f


def after(k, x, model, result, before, proxies):
    """Disagreement, counterfactual exposure and withheld public signs."""
    maps, info, q, minority = result
    old, count = maps[:, 0], maps[:, 1]
    delta = old ^ count
    f = public(k, x, result)
    f.update(pre_pairs=before['pairs'], pre_minority=before['minority'],
             pre_cluster=before['clustered'], pre_uncertain=before['uncertain'])
    f.update(holdout136.features(k, x, model))
    near = ex.vicinity(minority)
    f.update(disputed=total(delta), horizontal=total(delta[..., 0]),
             double=total(delta.all(-1)), near=total(delta & near[..., None]),
             measured_peer=total(delta & k[..., ::-1]),
             margin=total(np.abs(q-2048)*delta)//64)
    for label, guess in [('old', old), ('count', count)]:
        relation = guess[..., 0] ^ guess[..., 1]
        f[label+'_boundaries'] = boundaries(relation, np.ones_like(relation))[1]
        f[label+'_minority'] = total(relation ^ info['majority'][:, None, None])
        for j in (0, 1):
            a = guess[..., j]
            f[label+'_changes'+str(j)] = boundaries(a, np.ones_like(a))[1]
        # Simulate once on each map using the same independent proxy draws.
        visits, pivotal, temporal = influence133.signals(guess, *proxies)
        f[label+'_visits'] = total(delta*visits)//16
        f[label+'_pivotal'] = total(delta*pivotal)//16
        f[label+'_temporal'] = total(delta*temporal)//16
        f[label+'_peak'] = (delta*temporal).max((1, 2, 3))
    return f


def matrix(f):
    data = np.stack(list(f.values()), axis=1)
    if data.dtype.kind not in 'iu' or (data < 0).any() or (data > 65535).any():
        raise ValueError('Expected bounded integer inputs')
    return data.astype(np.int64, copy=False)
