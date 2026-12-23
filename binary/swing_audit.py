"""Additional statistics on the result tables and review samples of 054–058.

No retraining. Only the frozen-versus-swapped contrast was specified in advance
among these supplemental comparisons. The square-term analysis is exploratory.
"""
from statistics import mean, stdev

import numpy as np

from free_fit import FREQ, Law
from free_laws import LABELS, certified
from free_plan import transition


def contrast(summary, group, x, y):
    a, b = [summary['score_columns'].index(group+'/'+key) for key in (x, y)]
    n = summary['denominators'][a]
    if n != summary['denominators'][b]:
        raise ValueError('Incomparable samples')
    delta = [(row[a]-row[b])/n for row in summary['block_scores']]
    return dict(gain=mean(delta), se=stdev(delta)/len(delta)**.5)


def accepted(summary):
    """Measure accuracy among claims, using counts across blocks, not all possible pairs."""
    values = summary['totals']
    result = {}
    for k, info in values['recall'].items():
        hits, bad = info['correct'], values['false'][k]['correct']
        result[k] = dict(correct=hits, false=bad, accepted=hits+bad,
                         precision=hits/(hits+bad) if hits+bad else None)
    return result


def ratio_links(spec):
    """Test the two links to the w-squared coefficient in a 054 proposal list."""
    rows = spec['ids'][:spec['accepted']]
    claims = [tuple(row) for row in rows]
    i, j, k = [LABELS.index('shoulder / '+name+' sin(r)') for name in ('v²', 'vw', 'w²')]
    links = [(i, k, 1, 1), (j, k, 2, 1)]
    a = LABELS.index('shoulder / cos(r) v² sin(r)')
    b = LABELS.index('denominator / cos²(r)')
    opposite = (a, b, -1, 1)
    return dict(rank_opposite=claims.index(opposite)+1 if opposite in claims else None,
                accepted=len(rows), true=len(set(claims) & certified()),
                rank_v2=claims.index(links[0])+1 if links[0] in claims else None,
                rank_vw=claims.index(links[1])+1 if links[1] in claims else None)


def square(trace):
    """Look for 1:2:1 in the independent 056 grammar with no ratio constraints."""
    idx = list(map(tuple, FREQ)).index((0, 1))
    start = 3+7*idx+1
    weights = np.array([m['weights'] for m in trace['learned']])[:, start:start+3, 0]
    lengths = np.array(trace['lengths'])
    nominal = (lengths == [.4, .3]).all(1)
    def group(x):
        defined = abs(x[:, 2]) > 1.e-10
        fractions = np.divide(x[:, :2], x[:, 2:], out=np.zeros_like(x[:, :2]), where=defined[:, None])
        error = np.max(abs(fractions/[1., 2.]-1.), axis=1)
        return dict(bodies=len(x), undefined=int((~defined).sum()),
                    within_one_percent=int((error <= .01).sum()),
                    within_point_one_percent=int((error <= .001).sum()),
                    within_point_zero_one_percent=int((error <= .0001).sum()),
                    median=np.median(fractions[defined], axis=0).tolist() if defined.any() else None,
                    maximum_relative_error=float(error.max()))
    # In the broader Fourier dictionary both cos²(r) and sin(r)cos(r)
    # acquire a factor of 1/2 on the second harmonic. The ratio survives.
    harmonic = list(map(tuple, FREQ)).index((0, 2))
    column = 3+7*harmonic+1
    c = np.array([m['factor'] for m in trace['learned']])
    z = np.array([m['weights'][column][0] for m in trace['learned']])
    matches = np.array([m['index'] == harmonic for m in trace['learned']])
    error = abs(1.+np.divide(z, c, out=np.zeros_like(z), where=abs(c) > 1.e-10))
    opposite = dict(n=len(c), harmonic=int(matches.sum()), first=[float(z[0]), float(c[0])],
                    within_point_one_percent=int(np.sum(matches & (error <= .001))),
                    within_point_zero_one_percent=int(np.sum(matches & (error <= .0001))))
    return dict(first_weights=weights[0].tolist(), opposite=opposite, original=group(weights[nominal]),
                shifted=group(weights[~nominal]), all=group(weights))


def plan_defect(model):
    """Evaluate the learned equation along the exported computed plan."""
    x = np.array(model['path'])
    u = np.array(model['torque'])
    predicted = transition(Law(**model['equation']), np.column_stack((x[:-1], u)))
    delta = np.max(abs(predicted-x[1:]))
    np.testing.assert_allclose(delta, model['residual'], rtol=0., atol=1.e-8)
    return float(delta)


def notes(summaries, models, traces):
    return dict(
        threshold_precision=accepted(summaries['054']),
        frozen_minus_swapped=contrast(summaries['058'], 'settle', 'frozen', 'swapped'),
        exported_plan_defects={s: plan_defect(models[s]) for s in ('057', '058')},
        exploratory=dict(
            exported_relations=ratio_links(models['054']['proposals']),
            sampled_relations=ratio_links(traces['054']['proposals']['pooled']),
            sampled_square=square(traces['056'])))
