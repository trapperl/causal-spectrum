"""134. Per-world paired decisions, exact-path transitions and routing diagnostics."""
from hashlib import sha256

import numpy as np

from study130 import paired
import study134 as s


def _summary(score, info):
    y = score['errors']
    n = len(y)
    exact = (y == 0).astype(np.int64)
    routes = int(info['use_u'].sum())
    witnesses = info['zeros']+info['ones']
    q = dict(worlds=n, uncertainty_choices=routes, proxy_paths=32*(n-routes),
             min_pairs=int(witnesses.min()), sum_pairs=int(witnesses.sum()),
             below_threshold=int((witnesses < 16).sum()),
             conflicting=int(((info['zeros'] > 0) & (info['ones'] > 0)).sum()),
             overlap=int(info['overlap'].sum()))
    totals = {}
    for j, name in enumerate(s.adapt.POLICIES):
        totals[name] = dict(errors=int(y[:, j].sum()), mean_errors=float(y[:, j].mean()),
                            paths=int(exact[:, j].sum()),
                            exact_maps=int((score['link_errors'][:, j] == 0).sum()),
                            link_errors=int(score['link_errors'][:, j].sum()),
                            contradiction=int(score['contradiction'][:, j].sum()),
                            curve=score['curve'][:, j].sum(0).tolist())
    q['totals'] = totals
    # Exact expectation over all assignments with the same number of U choices.
    q['random_assignment'] = {
        key: (routes*totals['uncertainty'][key]+(n-routes)*totals['combined'][key])/n
        for key in ('errors', 'paths')}
    q['exact_patterns'] = np.bincount(exact @ [4, 2, 1], minlength=8).tolist()
    if n > 1:
        q['comparisons'] = {}
        for a, b in [(0, 2), (1, 2), (0, 1)]:
            label = s.adapt.POLICIES[b]+'_vs_'+s.adapt.POLICIES[a]
            errors = paired(y[:, a]-y[:, b])
            control = int(y[:, a].sum())
            errors['relative'] = errors['total']/control if control else None
            q['comparisons'][label] = dict(errors=errors, paths=paired(exact[:, b]-exact[:, a]))
    return q


def summarize(rows, worlds):
    if not rows or worlds < 2:
        raise ValueError('Empty study')
    def merge(i):
        return {k: np.concatenate([r[i][k] for r in rows]) for k in rows[0][i]}
    score, info = merge(0), merge(1)
    for name, item in score.items():
        shape = (worlds, 3, 16) if name == 'curve' else (worlds, 3)
        if item.shape != shape or item.dtype.kind != 'i' or (item < 0).any():
            raise ValueError('Invalid '+name)
    if any(x.shape != (worlds,) for x in info.values()):
        raise ValueError('Invalid observation counts')
    a = info['use_u']
    zero, one = info['zeros'], info['ones']
    curve = score['curve']
    if (a.dtype != np.bool_ or (zero < 0).any() or (one < 0).any() or (zero+one > 576).any()
            or not np.array_equal(a, (zero+one >= 16) & ((zero == 0) | (one == 0)))
            or not np.array_equal(curve.sum(-1), score['errors']) or (curve > 288).any()
            or (curve % 2).any() or (score['contradiction'] > 1).any()
            or ((score['contradiction'] == 0) & ((zero*one > 0)[:, None])).any()
            or (info['constant'][:, None] & (score['contradiction'] > 0)).any()
            or (info['overlap'] > 144).any()
            or any(not np.array_equal(x[:, 2], x[np.arange(worlds), (~a).astype(int)])
                   for x in score.values())):
        raise ValueError('Inconsistent switch, reply or forecast')
    result = _summary(score, info)
    result['digest'] = sha256(b''.join(row[2] for row in rows)).hexdigest()
    result['global_worlds'] = int(info['constant'].sum())
    result['global_using_combined'] = int((~a & info['constant']).sum())
    result['varying_using_uncertainty'] = int((a & ~info['constant']).sum())
    groups = ({'observed': info['spot'], 'unobserved': ~info['spot']} if 'spot' in info
              else {'global': info['constant'], 'regional': ~info['constant']})
    result['groups'] = {}
    for name, sel in groups.items():
        if sel.any() and not sel.all():
            result['groups'][name] = _summary(*({k: x[sel] for k, x in col.items()}
                                                for col in (score, info)))
    if 'spot' in info:
        result['exception_observed'] = int(info['spot'].sum())
        result['exception_expected_given_boards'] = result['sum_pairs']/576
        for j, name in enumerate(s.adapt.POLICIES):
            newly = ~info['spot'] & (score['contradiction'][:, j] == 1)
            result['totals'][name].update(new_conflict=int(newly.sum()),
                                         errors_on_new_conflict=int(score['errors'][newly, j].sum()))
    return result


def decision(test, pilot=False):
    streams = s.PILOT if pilot else s.FINAL
    if set(test) != set(streams) or any(test[k]['worlds'] != s.BATCH*s.BATCHES[k] for k in streams):
        raise ValueError('Incomplete study')
    checks = {}
    for key in streams[:2]:
        c = test[key]['comparisons']
        checks[key+'_beats_uncertainty'] = c['adaptive_vs_uncertainty']['errors']['supported']
        checks[key+'_retains_combined'] = c['adaptive_vs_combined']['errors']['total'] >= 0
    c = test[streams[0]]['comparisons']
    checks['familiar_paths_vs_combined'] = c['adaptive_vs_combined']['paths']['supported']
    checks['familiar_paths_vs_uncertainty'] = c['adaptive_vs_uncertainty']['paths']['total'] >= 0
    return dict(checks=checks, passed=all(checks.values()))
