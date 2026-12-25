"""136. How much paired regret did the learned selector avoid?"""
from hashlib import sha256
import numpy as np

from study130 import paired
from study136 import ARMS, QUOTA, world


def compare(control, chosen):
    result = paired(control-chosen)
    denom = int(control.sum())
    result['relative'] = result['total']/denom if denom else None
    return result


def _summary(data):
    y, changes = data['errors'], data['change']
    n = len(y)
    old, count, fallback, before, selected, basic, free, budget = y.T
    better = fallback > old
    worse = fallback < old
    # After scoring only. Neither the oracle nor the hidden class enters a fit.
    ceiling = np.minimum(old, fallback)
    avoidable = int((fallback-ceiling).sum())
    saved = int((fallback-selected).sum())
    catches = dict(available=int(better.sum()), caught=int((better & changes).sum()),
                   harmful=int((worse & changes).sum()), neutral=int(((old == fallback) & changes).sum()),
                   errors_saved=int((fallback-selected)[better].sum()),
                   errors_added=int((selected-fallback)[worse].sum()))
    result = dict(worlds=n, distinct=int(data['distinct'].sum()), unlocked=int(data['unlocked'].sum()),
                  eligible=int(data['eligible'].sum()), clustered=int(data['cluster'].sum()),
                  switches=int(changes.sum()), catches=catches, asked=int(data['ask'].sum()),
                  oracle_errors=int(ceiling.sum()), oracle_mean=float(ceiling.mean()),
                  avoidable=avoidable, remaining=int((selected-ceiling).sum()),
                  recovered=saved/avoidable if avoidable else None,
                  totals={})
    for j, name in enumerate(ARMS):
        result['totals'][name] = dict(errors=int(y[:, j].sum()), mean_errors=float(y[:, j].mean()),
                                      paths=int((y[:, j] == 0).sum()),
                                      link_errors=int(data['links'][:, j].sum()))
    if n >= 2:
        result['vs'] = {key: compare(y[:, ARMS.index(key)], selected)
                        for key in ('original', 'fallback', 'basic', 'free', 'count')}
        result['free_vs_fallback'] = compare(fallback, free)
        result['paths_vs_fallback'] = paired((selected == 0).astype(int)-(fallback == 0))
    return result


def summarize(rows, split):
    if len(rows) != world.BATCHES[split]:
        raise ValueError('Incomplete stream')
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0] if k != 'digest'}
    y = data['errors']
    n = world.BATCH*len(rows)
    if (y.shape != (n, len(ARMS)) or y.dtype.kind != 'i' or (y < 0).any()
            or (y > 16*288).any() or (y % 2).any()
            or not np.array_equal(y == 0, data['exact'])
            or not (data['ask'].reshape(-1, world.BATCH).sum(1) == QUOTA).all()
            or not np.array_equal(data['change'], (data['predictions'][:, 0] > 0) & data['distinct'])
            or not np.array_equal(data['distinct'], data['unlocked'] & ~data['cluster'])):
        raise ValueError('Inconsistent selection')
    for name in ('errors', 'links'):
        old, count, fallback, before, selected, basic, free, budget = data[name].T
        if (not np.array_equal(fallback, np.where(data['cluster'], old, count))
                or not np.array_equal(selected, np.where(data['change'], old, fallback))
                or not np.array_equal(basic, np.where(data['predictions'][:, 1] > 0, old, fallback))
                or not np.array_equal(free, np.where(data['predictions'][:, 2] > 0, old, count))
                or not np.array_equal(budget, np.where(data['ask'], fallback, before))):
            raise ValueError('Incorrect outcome for '+name)
    out = _summary(data)
    out['digest'] = sha256(b''.join(r['digest'] for r in rows)).hexdigest()
    out['groups'] = {}
    codes = data['codes']
    if codes.min() < 0 or codes.max() >= len(world.KINDS):
        raise ValueError('Bad family code')
    for code in np.unique(codes):
        sel = codes == code
        if not sel.all():
            out['groups'][world.KINDS[int(code)]] = _summary({k: a[sel] for k, a in data.items()})
    # A random quota of 24 per 32 has exactly the same mean cost. Pair
    # differences at cohort level because rankings couple choices in a batch.
    _, _, f, b, _, _, _, z = y.T
    expected4 = 3*f+b
    gain4 = (expected4-4*z).reshape(-1, world.BATCH).sum(1)
    quota = paired(gain4)
    out['quota'] = dict(cohorts=len(rows), random_mean=float(expected4.mean()/4),
                        gain=quota['gain']/(4*world.BATCH), se=quota['se']/(4*world.BATCH),
                        supported=quota['supported'], scaled_stats=quota)
    return out


def decision(test, pilot=False):
    keys = world.PILOT if pilot else world.FINAL
    if set(test) != set(keys) or any(test[k]['worlds'] != world.BATCHES[k]*world.BATCH for k in keys):
        raise ValueError('Incomplete test')
    checks = {k+'_vs_'+name: test[k]['vs'][name]['supported']
              for k in keys[:2] for name in ('original', 'fallback')}
    for k in keys[2:]:
        t = test[k]['totals']
        checks['retain_'+k] = 100*t['selector']['errors'] <= 101*t['fallback']['errors']
    return dict(checks=checks, passed=all(checks.values()))
