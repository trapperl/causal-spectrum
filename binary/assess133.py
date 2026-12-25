"""133. Paired world-level error comparisons, concentration and propagation."""
from hashlib import sha256

import numpy as np

import study133 as s
from study130 import paired


def _merge(rows, position):
    return {k: np.concatenate([row[position][k] for row in rows]) for k in rows[0][position]}


def compare(control, candidate):
    result = paired(control.astype(np.int64)-candidate)
    total = int(control.sum())
    result['relative'] = result['total']/total if total else None
    return result


def _summary(score, choices, pair):
    n = len(score['errors'])
    names = s.ARMS+s.DIAGNOSTIC
    curve = score['curve']
    totals = {}
    for j, name in enumerate(names):
        record = {k: int(a[:, j].sum()) for k, a in score.items() if k not in ('curve', 'first_bad')}
        if name in s.ARMS:
            record.update({k: int(v[:, j].sum()) for k, v in choices.items()})
            record['same_as_uncertainty'] = int((choices['overlap'][:, j] == 144).sum())
        sites = score['wrong_sites'][:, j]
        expected = 2*int((sites*(sites-1)).sum())/575
        record.update(curve=curve[:, j].sum(0).tolist(),
                      first_bad=np.bincount(score['first_bad'][:, j], minlength=17).tolist(),
                      exact_maps=int((score['link_errors'][:, j] == 0).sum()),
                      paths=int((score['errors'][:, j] == 0).sum()),
                      any_rejoin=int((score['rejoined'][:, j] > 0).sum()),
                      expected_pairs_uniform=expected,
                      pair_ratio=record['wrong_pairs']/expected if expected else None,
                      mean_errors=record['errors']/n)
        totals[name] = record
    info = dict(sum_group_size=int(pair['sizes'].sum()), min_group_size=int(pair['sizes'].min()),
                sum_matched_u=int(pair['utility'][:, 0].sum()),
                vertical=int(pair['vertical'].sum()), sum_temporal=pair['temporal'].sum(0).tolist(),
                score_ties=int((pair['temporal'][:, 0] == pair['temporal'][:, 1]).sum()))
    result = dict(worlds=n, totals=totals, matched=info)
    if n >= 2:
        y = score['errors']
        main = s.ARMS.index('combined')
        result['vs_combined'] = {a: compare(y[:, j], y[:, main]) for j, a in enumerate(s.ARMS) if j != main}
        result['vs_baseline'] = {a: compare(y[:, 0], y[:, j]) for j, a in enumerate(s.ARMS) if j}
        result['diagnostic'] = dict(high_minus_low=compare(y[:, -1], y[:, -2]),
                                    divergence=compare((y[:, -1] > 0).astype(int), (y[:, -2] > 0).astype(int)))
        metrics = dict(first=curve[..., 0], last=curve[..., -1],
                       imperfect=(y > 0).astype(int), **{k: score[k] for k in
                       ('link_errors', 'direct', 'propagated', 'canceled', 'persistent')})
        result['baseline_minus_combined'] = {k: compare(x[:, 0], x[:, main]) for k, x in metrics.items()}
    return result


def summarize(rows, worlds):
    if not rows or worlds < 2:
        raise ValueError('Missing paired observations')
    score, choices, pair = (_merge(rows, i) for i in range(3))
    constant = np.concatenate([row[3] for row in rows])
    n = len(s.ARMS)
    for block, width in [(score, n+2), (choices, n)]:
        for name, values in block.items():
            shape = (worlds, width, 16) if name == 'curve' else (worlds, width)
            if values.shape != shape or values.dtype.kind not in 'iu' or (values < 0).any():
                raise ValueError('Invalid '+name)
    curve = score['curve']
    if (constant.shape != (worlds,) or constant.dtype != np.bool_
            or not (choices['new_links'] == 144).all() or (choices['vertical'] > 1).any()
            or (curve > 288).any() or (curve % 2).any()
            or not np.array_equal(curve.sum(-1), score['errors'])
            or not np.array_equal(np.where(curve.any(-1), (curve > 0).argmax(-1)+1, 0), score['first_bad'])
            or not np.array_equal(score['errors'], score['direct']+score['propagated']-score['canceled'])
            or not np.array_equal(score['errors'], score['new']+score['persistent'])
            or not np.array_equal(score['resolved'], score['new']-curve[..., -1])
            or (score['link_errors'][:, -2:] != 1).any()
            or (pair['utility'][:, 0] != pair['utility'][:, 1]).any()
            or (pair['temporal'][:, 0] > pair['temporal'][:, 1]).any()):
        raise ValueError('Inconsistent study counts')
    result = _summary(score, choices, pair)
    result['digest'] = sha256(b''.join(row[4] for row in rows)).hexdigest()
    result['groups'] = {}
    for name, keep in [('global', constant), ('regional', ~constant)]:
        if keep.any():
            # Avoid duplicating the entire transfer report for a single group.
            result['groups'][name] = (dict(worlds=worlds, full_stream=True) if keep.all() else
                                      _summary(*({k: v[keep] for k, v in block.items()}
                                                 for block in (score, choices, pair))))
    return result


def decision(test, pilot=False):
    n = s.BATCH*(s.PRACTICE if pilot else s.BATCHES)
    streams = s.PILOT if pilot else s.FINAL
    if set(test) != set(streams) or any(r['worlds'] != n for r in test.values()):
        raise ValueError('Incomplete study')
    checks = {k: {a: test[k]['vs_combined'][a]['supported'] for a in s.PRIMARY} for k in streams}
    return dict(passed=all(all(v.values()) for v in checks.values()), primary=checks,
                one_percent=all((r['vs_combined'][a]['relative'] or 0.) >= .01
                                for r in test.values() for a in s.PRIMARY),
                single_flip=all(r['diagnostic']['high_minus_low']['supported'] for r in test.values()))
