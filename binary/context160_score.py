"""160. Paired comparisons for fixed maps on a single rotation, then pooling.

Each physical arm retains 159's integer totals. Divide pair_totals and
joint_total by windows*unit, total by den*unit. Divide every contrast
(including path, seed deltas, margins, bounds and radii) by contrast_den*unit.
contrast_den = 4*den permits exact means over the four shuffled maps without
ever combining forecasts. X_Y is loss(X)-loss(Y), positive in favor of Y.
Collision diagnostics use unrounded [numerator, denominator] fractions.
"""
import ctypes as ct
from fractions import Fraction
from itertools import chain
from pathlib import Path
from random import Random
from time import perf_counter_ns

from distill158_score import PAIRS, UNIT, _marginals, _pair, _require, _worst
from distill159_score import _arm, _changes, _sum_six


FIXED = ('D', 'R', 'B8', 'C', 'H', 'N0', 'T8', 'T', 'A8', 'A')
SHUFFLES = {'N': 'C', 'Z': 'T', 'Y': 'T'}
REPEATS = {x: tuple(f'{x}_{i}' for i in range(4)) for x in SHUFFLES}
MATCHED = FIXED + tuple(chain.from_iterable(REPEATS.values()))
ARMS = MATCHED + ('U',)
PRIMARY = ('D_C', 'T_C')
DIAGNOSTICS = ('B8_C', 'N0_C', 'H_C', 'T8_T', 'Z_T', 'Y_T', 'A_T')
CONTRASTS = PRIMARY + DIAGNOSTICS
PATH = ('D_R', 'R_B8', 'B8_A8', 'A8_A', 'A_T')
COLLISION = ('D', 'C', 'T')
REPS = 42000
_library = None


def load(path):
    global _library
    lib = ct.CDLL(str(Path(path).resolve()))
    fn = lib.context160_boot
    vec, u = ct.POINTER(ct.c_int64), ct.c_uint64
    fn.argtypes = (vec, u, u, u, vec, u)
    fn.restype = ct.c_int
    _library = lib
    return lib


def _scaled(values):
    """Express one original's losses or a fold's totals in quarter units."""
    return {**{k: 4*v for k, v in values.items()},
            **{x: sum(values[k] for k in keys) for x, keys in REPEATS.items()}}


def _delta(values, name):
    x, y = name.split('_')
    return values[x] - values[y]


def _draws(rows, fold):
    _require(_library is not None, 'call load(path) first')
    n, width = len(rows), len(CONTRASTS)
    _require(0 < n <= 13730 and all(len(row) == width for row in rows),
             'invalid resampling shape')
    _require(all(type(v) is int and abs(v) <= 96*UNIT for row in rows for v in row),
             'source contrast out of bounds')
    flat = (ct.c_int64 * (n * width))(*chain.from_iterable(rows))
    out = (ct.c_int64 * (REPS * width))()
    status = _library.context160_boot(flat, n, width, fold, out, REPS)
    _require(status == 0, 'invalid bootstrap input')
    return {k: out[j::width] for j, k in enumerate(CONTRASTS)}


def _spread(draw, observed, primary):
    _require(len(draw) == REPS, 'wrong number of draws')
    if primary:
        return max(0, sorted(draw)[41650 - 1] - observed)
    return sorted(abs(x - observed) for x in draw)[41900 - 1]


def _bootstrap(rows, fold, totals):
    paired = []
    for row in rows:
        values = _scaled(dict(zip(ARMS, row, strict=True)))
        paired.append([_delta(values, k) for k in CONTRASTS])
    samples = _draws(paired, fold)
    spreads = {}
    for k, col in zip(CONTRASTS, zip(*paired)):
        observed = _delta(totals, k)
        _require(observed == sum(col), 'source contrast mismatch')
        spreads[k] = _spread(samples[k], observed, k in PRIMARY)
    return spreads


def _ratio(x):
    return [x.numerator, x.denominator]


def _collision(routes, forecasts, actual, picks):
    """Disjoint siblings within each half. Sum exact losses by group."""
    halves = [{}, {}]
    for i, (role, y) in enumerate(zip(routes, actual, strict=True)):
        half = halves[(i % 2) ^ picks[i // 2]]
        if role not in half:
            half[role] = [[0]*4 for _ in PAIRS]
        for counts, (a, b) in zip(half[role], PAIRS):
            counts[_pair(y, a, b)] += 1
    hits, loss = Fraction(0), Fraction(0)
    singleton = False
    for half in halves:
        _require(sum(sum(c[0]) for c in half.values()) == len(picks), 'wrong half size')
        for role, counts in half.items():
            marginals, _ = _marginals(forecasts[role])
            m = sum(counts[0])
            singleton |= m == 1
            for observed, p in zip(counts, marginals):
                d = sum(p)
                loss += Fraction(m*(d*d + sum(x*x for x in p)) -
                                 2*d*sum(x*y for x, y in zip(p, observed)), d*d)
                if m > 1:
                    hits += Fraction(sum(x*(x-1) for x in observed), m-1)
    den = 12 * len(picks)
    return _collision_values(loss/den, None if singleton else hits/den)


def _collision_values(b, q):
    return dict(B=_ratio(b), Q=None if q is None else _ratio(q),
                E=None if q is None else _ratio(b + q - 1))


def _decompose(values):
    out = {}
    for key in ('D_T', 'D_C', 'C_T'):
        old, new = [values[x] for x in key.split('_')]
        drop = Fraction(*old['B']) - Fraction(*new['B'])
        ok = old['Q'] is not None and new['Q'] is not None
        split = dict(available=ok, loss_drop=_ratio(drop), Q_rise=None, E_fall=None)
        if ok:
            rise = Fraction(*new['Q']) - Fraction(*old['Q'])
            fall = Fraction(*old['E']) - Fraction(*new['E'])
            _require(rise + fall == drop, 'unrounded loss split does not add up')
            split.update(Q_rise=_ratio(rise), E_fall=_ratio(fall))
        out[key] = split
    return dict(arms=values, decomposition=out)


def _pool_collisions(scores):
    # No matching across rotations. A singleton in either half of any fold
    # makes that map's Q and E unavailable, without changing the Brier score.
    n = sum(s['originals'] for s in scores)
    def weighted(arm, key):
        result = Fraction(0)
        for s in scores:
            value = s['collision']['arms'][arm][key]
            if value is None:
                return None
            result += s['originals'] * Fraction(*value)
        return result/n
    return {k: _collision_values(weighted(k, 'B'), weighted(k, 'Q')) for k in COLLISION}


def _primary(delta, penalty, margin, direct, matched):
    lower = delta - penalty
    point = delta >= (margin if direct else -2*margin)
    confidence = lower > 0 if direct else lower >= -2*margin
    status = ('unmatched_budget' if not matched else 'fail' if not point else
              'pass' if confidence else 'inconclusive')
    return dict(delta=delta, penalty=penalty, lower=lower, point_ok=point,
                bound_ok=confidence, verdict=status)


def _diagnostic(delta, radius, margin, matched):
    supported = matched and abs(delta) >= margin and abs(delta) > radius
    tie = matched and abs(delta) + radius <= margin
    # At exactly +/-margin with zero radius both tests hold. Retain both flags.
    status = ('unmatched_budget' if not matched else 'positive' if supported and delta > 0
              else 'negative' if supported else 'practical_tie' if tie else 'unresolved')
    return dict(delta=delta, radius=radius, lower=delta-radius, upper=delta+radius,
                direction_supported=supported, practical_tie=tie, verdict=status)


def _sign(v):
    return (v > 0) - (v < 0)


def _directions(item, deltas):
    item.update(fold_deltas=deltas, fold_signs=list(map(_sign, deltas)),
                opposing_signs=min(deltas) < 0 < max(deltas),
                reversed_folds=[i for i, v in enumerate(deltas) if v*item['delta'] < 0])
    _require(item['delta'] == sum(deltas), 'fold weighting error')


def _summarize(n, arms, budget, collision, spreads, scores=None):
    den = 12*n
    margin = 4*den*(UNIT // 1000)
    totals = _scaled({k: a['total'] for k, a in arms.items()})
    matched = dict(budget)
    for x, keys in REPEATS.items():
        matched[x] = all(budget[k] for k in keys)
    result = dict(originals=n, windows=2*n, unit=UNIT, den=den, contrast_den=4*den,
                  pairs=list(map(list, PAIRS)), margin=margin, arms=arms, budget_ok=budget,
                  unmatched=[k for k in ARMS if k != 'U' and not budget[k]],
                  conditions={}, diagnostics={}, collision=_decompose(collision))
    for name in CONTRASTS:
        left, right = name.split('_')
        d = _delta(totals, name)
        ok = matched[left] and matched[right]
        if name in PRIMARY:
            section = 'conditions'
            item = _primary(d, spreads[name], margin, name == 'D_C', ok)
        else:
            section = 'diagnostics'
            item = _diagnostic(d, spreads[name], margin, ok)
        result[section][name] = item
        if scores:
            _directions(item, [s[section][name]['delta'] for s in scores])
            _require(item['lower'] == sum(s[section][name]['lower'] for s in scores),
                     'weighted lower bound mismatch')
            if section == 'diagnostics':
                _require(item['upper'] == sum(s[section][name]['upper'] for s in scores),
                         'weighted upper bound mismatch')
    conditions, diagnostics = result['conditions'], result['diagnostics']
    statuses = {c['verdict'] for c in conditions.values()}
    result['primary'] = next(v for v in ('unmatched_budget', 'fail', 'inconclusive', 'pass')
                             if v in statuses)
    result['headline'] = dict(primary=result['primary'], **conditions, H_C=diagnostics['H_C'])
    result['warnings'] = dict(direct=spreads['D_C'] >= margin, teacher=spreads['T_C'] > 2*margin,
                              diagnostics=[k for k in DIAGNOSTICS if spreads[k] > margin])
    result['teacher_gap_required'] = spreads['T_C'] - 2*margin
    gap = _delta(totals, 'D_T')
    result['fraction_retained'] = (_ratio(Fraction(conditions['D_C']['delta'], gap))
                                   if gap > 0 else None)
    steps = {k: _delta(totals, k) for k in PATH}
    _require(sum(steps.values()) == gap, 'path does not telescope')
    result.update(path=steps, D_T=gap, T8_A8=_delta(totals, 'T8_A8'),
                  N_N0=_delta(totals, 'N_N0'))

    # These are differences of losses, not losses of a mean forecast.
    result['shuffles'] = {}
    for x, y in SHUFFLES.items():
        deltas = [totals[k] - totals[y] for k in REPEATS[x]]
        avg = totals[x] - totals[y]
        _require(sum(deltas) == 4*avg, 'shuffle average mismatch')
        entry = dict(reference=y, delta=avg, seed_deltas=deltas, seed_signs=list(map(_sign, deltas)),
                     minimum=min(deltas), maximum=max(deltas), budget_ok=matched[x] and matched[y])
        if scores:
            _directions(entry, [s['shuffles'][x]['delta'] for s in scores])
        result['shuffles'][x] = entry

    # Question and joint differences use the same 4*den denominator as all
    # other contrasts. The largest deterioration is signed, even if negative.
    for item in arms.values():
        costs = [24*(p-u) for p, u in zip(item['pair_totals'], arms['U']['pair_totals'])]
        item.update(minus_U_by_question=costs, worst_change_vs_U=max(costs),
                    worst_questions=_worst(costs))
    result['U_C'] = dict(delta=_delta(totals, 'U_C'),
                         by_question=[-v for v in arms['C']['minus_U_by_question']],
                         joint=24*(arms['U']['joint_total'] - arms['C']['joint_total']))
    if scores:
        result.update(folds=[0, 1, 2], fold_contrast_dens=[s['contrast_den'] for s in scores])
        _directions(result['U_C'], [s['U_C']['delta'] for s in scores])
    return result


def _mode_changes(modes):
    # Include each individual shuffle. There is no averaged modal forecast.
    pairs = [(k, ref) for ref in ('C', 'T') for k in ARMS if k != ref]
    pairs.extend(tuple(k.split('_')) for k in PATH + ('T8_A8',))
    return {a+'_'+b: _changes(modes[a], modes[b]) for a, b in pairs}


def score(predictions, actual, *, fold, routes, budget_ok):
    """Score frozen predictions. Consecutive pairs are windows of one original."""
    start = perf_counter_ns()
    w = len(actual)
    _require(type(fold) is int and fold in range(4), 'invalid score fold')
    _require(0 < w <= 2*13730 and w % 2 == 0, 'two windows per original required')
    _require(all(type(v) is int and 0 <= v < 16 for v in actual), 'invalid actual answer')
    _require(set(predictions) == set(routes) == set(ARMS) and
             all(len(predictions[k]) == len(routes[k]) == w for k in ARMS),
             'missing or misaligned forecasts')
    _require(set(MATCHED) <= set(budget_ok) <= set(ARMS)
             and all(type(v) is bool for v in budget_ok.values()),
             'invalid budget flags')
    n = w // 2
    rng = Random(16030 + fold)
    picks = [rng.getrandbits(1) for _ in range(n)]
    arms, modes, collision = {}, {}, {}
    rows = [[0]*len(ARMS) for _ in range(n)]
    for j, k in enumerate(ARMS):
        arms[k], modes[k] = _arm(predictions[k], actual, rows, j)
        forecasts = {}
        for role, p in zip(routes[k], predictions[k], strict=True):
            _require(type(role) is int and 0 <= role <= 256, 'invalid group ID')
            p = tuple(p)
            _require(forecasts.setdefault(role, p) == p, 'inconsistent forecast for one group')
        _require(k == 'U' or len(forecasts) <= 17, 'more than 16 groups and fallback')
        if k in COLLISION:
            collision[k] = _collision(routes[k], forecasts, actual, picks)
    totals = _scaled({k: a['total'] for k, a in arms.items()})
    t = perf_counter_ns()
    spreads = _bootstrap(rows, fold, totals)
    bootstrap_ns = perf_counter_ns() - t
    result = _summarize(n, arms, {k: budget_ok[k] for k in MATCHED}, collision, spreads)
    result.update(fold=fold, replay=fold == 3, collision_seed=16030 + fold,
                  mode_changes=_mode_changes(modes),
                  bootstrap=dict(seed=16010 + fold, rng='mt19937_64 rejection modulo n',
                                 replicates=REPS, primary_rank=41650,
                                 diagnostic_absolute_rank=41900))
    for a, x in enumerate(SHUFFLES, 1):
        result['shuffles'][x]['seeds'] = [160000 + 1000*fold + 100*a + b for b in range(4)]
    result['elapsed_ns'] = dict(scoring=perf_counter_ns()-start-bootstrap_ns,
                                resampling=bootstrap_ns)
    return result


def aggregate(scores):
    """Weight by original count, pooling bounds separately over folds 0–2."""
    scores = sorted(scores, key=lambda s: s['fold'])
    _require([s['fold'] for s in scores] == [0, 1, 2], 'need folds 0, 1 and 2 once each')
    for s in scores:
        _require(not s['replay'] and s['unit'] == UNIT and s['originals'] > 0
                 and s['contrast_den'] == 4*s['den'] == 24*s['windows'] == 48*s['originals']
                 and s['bootstrap']['seed'] == 16010+s['fold']
                 and s['bootstrap']['replicates'] == REPS and s['bootstrap']['primary_rank'] == 41650
                 and s['bootstrap']['diagnostic_absolute_rank'] == 41900, 'inconsistent rotation')
    n = sum(s['originals'] for s in scores)
    arms = {}
    for k in ARMS:
        items = [s['arms'][k] for s in scores]
        _require(all(sum(a['pair_totals']) == a['total'] for a in items), 'invalid arm total')
        arms[k] = dict(pair_totals=_sum_six(items, 'pair_totals'),
                       joint_total=sum(a['joint_total'] for a in items),
                       total=sum(a['total'] for a in items))
    budget = {k: all(s['budget_ok'][k] for s in scores) for k in MATCHED}
    spreads = {k: sum(s['conditions'][k]['penalty'] for s in scores) for k in PRIMARY}
    spreads.update({k: sum(s['diagnostics'][k]['radius'] for s in scores) for k in DIAGNOSTICS})
    result = _summarize(n, arms, budget, _pool_collisions(scores), spreads, scores)
    changes = {}
    for k in scores[0]['mode_changes']:
        items = [s['mode_changes'][k] for s in scores]
        changes[k] = dict(changed_by_question=_sum_six(items, 'changed_by_question'),
                          changed_joint=sum(a['changed_joint'] for a in items))
    result['mode_changes'] = changes
    return result


def checks():
    """Artificial checks only, including independent small integer anchors."""
    _require(_primary(10, 9, 10, True, True)['verdict'] == 'pass'
             and _primary(10, 10, 10, True, True)['verdict'] == 'inconclusive'
             and _primary(9, 0, 10, True, True)['verdict'] == 'fail'
             and _primary(-19, 1, 10, False, True)['verdict'] == 'pass'
             and _primary(-20, 1, 10, False, True)['verdict'] == 'inconclusive'
             and _primary(-21, 0, 10, False, True)['verdict'] == 'fail', 'primary boundaries')
    for d, r, expected in [(10, 1, 'positive'), (-10, 1, 'negative'), (8, 2, 'practical_tie'),
                           (10, 10, 'unresolved'), (0, 11, 'unresolved')]:
        _require(_diagnostic(d, r, 10, True)['verdict'] == expected, 'diagnostic boundaries')
    _require(_spread(range(REPS), 10, True) == 41639 and _spread(range(REPS), REPS, True) == 0
             and _spread(range(REPS), REPS, False) == 41900, 'ranks or absolute centering')
    # Decimal digits store source multiplicities. First draws independently
    # derived from the mt19937_64 recurrence, with negative contrasts allowed.
    anchors = [[11102, 20210, 1121], [20021, 12110, 2201],
               [10112, 20201, 11021], [11021, 12101, 10103]]
    for f, expected in enumerate(anchors):
        rows = [[10**i - j for j in range(9)] for i in range(5)]
        samples = _draws(rows, f)
        _require(all(samples[k][:3] == [v-5*j for v in expected]
                     for j, k in enumerate(CONTRASTS)), 'seed or pairing')

    right, wrong, uniform = (1,) + (0,)*15, (0,)*15 + (1,), (1,)*16
    # Siblings always agree, but distinct originals never do. The collision
    # estimate must be zero and the negative calibration estimate must survive.
    p = {0: uniform, 1: uniform}
    q = _collision([0]*4, p, [0, 0, 15, 15], [1, 0])
    _require(q == dict(B=[3, 4], Q=[0, 1], E=[-1, 4]), 'sibling collision')
    _require(_collision([0]*4, p, [0, 15, 0, 15], [0, 0])['Q'] == [1, 1]
             and _collision([0, 0, 0, 1], p, [0]*4, [0, 0])['Q'] is None,
             'complementary halves or singleton')
    # One group, two out of three matching in each half. Compare its exact
    # nonuniform Brier to direct enumeration of individual squared errors.
    p = (2,) + (1,)*15
    exact = sum((Fraction(v, 17) - (j == y))**2 for y in (0, 0, 3)
                for j, v in enumerate((5, 4, 4, 4))) / 3
    q = _collision([0]*6, {0: p}, [0]*4+[15]*2, [1, 0, 0])
    _require(q['Q'] == [1, 3] and q['B'] == _ratio(exact), 'unrounded Brier or Q')

    def fixture(fold, d, c, t, h):
        w = len(d)
        pred = {k: [uniform]*w for k in ARMS}
        pred.update(D=d, C=c, T=t, H=h)
        for keys in REPEATS.values():
            for k, row in zip(keys, [right, wrong, right, wrong]):
                pred[k] = [row]*w
        routes = {k: [[right, wrong, uniform].index(row) for row in pred[k]] for k in ARMS}
        return score(pred, [0]*w, fold=fold, routes=routes, budget_ok=dict.fromkeys(MATCHED, True))

    # Exactly one error per original, in opposite windows, contributes no
    # paired uncertainty. Averaging forecasts would give a different answer.
    a = fixture(0, [right, wrong, wrong, right], [right]*4, [right]*4, [wrong]*4)
    unit = 96*UNIT
    _require(a['conditions']['D_C']['lower'] == unit and a['primary'] == 'pass'
             and a['diagnostics']['Z_T']['delta'] == a['shuffles']['N']['delta'] == unit
             and a['diagnostics']['H_C']['verdict'] == 'positive'
             and a['mode_changes']['U_C']['changed_by_question'] == [0]*6, 'paired losses')
    b = fixture(1, *([[right]*2]*4))
    c = fixture(2, [right]*2, [uniform]*2, [uniform]*2, [right]*2)
    pooled = aggregate([a, b, c])
    _require(pooled['conditions']['D_C']['delta'] == unit*5//8
             and pooled['conditions']['D_C']['reversed_folds'] == [2]
             and pooled['collision']['arms']['C']['Q'] is None
             and pooled['collision']['arms']['C']['B'] == [3, 16]
             and pooled['fraction_retained'] == [1, 1], 'fold weighting or singleton')
    b['budget_ok']['Y_0'] = False
    _require(aggregate([a, b, c])['diagnostics']['Y_T']['verdict'] == 'unmatched_budget',
             'unmatched shuffle')
    # Whole-source deviations are +/-2, irrespective of replicate order.
    x = [right, right, wrong, wrong]
    replay = fixture(3, x, x[::-1], x, x)
    _require(replay['conditions']['D_C']['penalty'] == 2*unit
             and replay['diagnostics']['H_C']['radius'] == 2*unit
             and replay['warnings']['direct'] and replay['warnings']['teacher']
             and 'H_C' in replay['warnings']['diagnostics'], 'replay warning')
    try:
        aggregate([a, b, replay])
    except ValueError:
        return
    raise AssertionError('pooled a replay')
