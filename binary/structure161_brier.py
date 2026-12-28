"""161 §6. Exact paired Brier contrasts for one frozen collection of maps.

Input order is fold 2 then fold 3, with two consecutive windows per original.
Each direction has its own count tables. No Brier decision pools the two
panels' source-level errors. Output fractions are [numerator, denominator].
Endpoint integers are rounded outwards at 10**-9 for display only.
"""
from fractions import Fraction
from math import isqrt, lcm

from distill158_score import PAIRS, _marginals, _pair, _require


ARMS = ('C', 'D', 'H', 'N0')
TABLES = ('fresh', 'reuse0', 'reuse1')
EFFECTS = ('F', 'R', 'J')
MARGIN = Fraction(1, 1000)
MULTIPLIER = Fraction(11, 4)
NANO = 10**9


def _ratio(x):
    return None if x is None else [x.numerator, x.denominator]


class _Widths:
    """Largest audited integer, including unreduced sums and endpoint tests."""
    def __init__(self):
        self.bits = 0

    def record(self, *values):
        for v in values:
            self.bits = max(self.bits, v.numerator.bit_length(), v.denominator.bit_length())


def _numerators(row):
    """Sum six four-bin squared errors for each possible joint truth.

    The denominator for the sum is sum(row)**2. Cache one vector per
    distinct prediction, rather than constructing a Fraction for each window.
    """
    pairs, _ = _marginals(row)
    d = sum(row)
    base = 6*d*d + sum(v*v for q in pairs for v in q)
    return tuple(base - 2*d*sum(q[_pair(y, a, b)] for q, (a, b) in zip(pairs, PAIRS))
                 for y in range(16))


def _moments(z, scale, widths):
    """Return mean and variance of mean for paired observations z[i]/scale."""
    n, total = len(z), sum(z)
    squares = sum(v*v for v in z)
    num = n*squares - total*total
    den = (n*scale)**2 * (n-1)
    _require(n >= 2 and num >= 0 and den > 0, 'invalid paired variance')
    widths.record(n*squares, total*total, num, den)
    return Fraction(total, n*scale), Fraction(num, den)


def _panel(predictions, actual, start, stop, widths):
    """Scale the small set of row denominators once in this direction."""
    n = stop-start
    region = slice(2*start, 2*stop)
    truth = actual[region]
    rows, denominators = {}, set()
    for t in TABLES:
        for k in ARMS:
            forecasts = list(map(tuple, predictions[t][k][region]))
            distinct = set(forecasts)
            _require(len(distinct) <= 17, 'too many rows in a readout')
            for row in distinct:
                _require(len(row) == 16 and all(type(x) is int and 0 < x < 2**32 for x in row),
                         'invalid add-one joint counts')
                denominators.add(sum(row))
            rows[t, k] = forecasts
    common = lcm(*denominators)**2
    scale = 12*common
    cache, losses, means = {}, {}, {}
    for t in TABLES:
        means[t] = {}
        for k in ARMS:
            forecast = rows[t, k]
            for p in set(forecast):
                if p not in cache:
                    factor = common // (sum(p)**2)
                    cache[p] = [v*factor for v in _numerators(p)]
            z = [cache[forecast[i]][truth[i]] + cache[forecast[i+1]][truth[i+1]]
                 for i in range(0, 2*n, 2)]
            _require(all(0 <= v <= 2*scale for v in z), 'Brier outside [0,2]')
            means[t][k] = Fraction(sum(z), n*scale)
            if k in ('C', 'D'):
                losses[t, k] = z
    means['reuse'] = {k: (means['reuse0'][k]+means['reuse1'][k])/2 for k in ARMS}

    # Twice the scale keeps the two reuse losses equally weighted. Form J
    # before its sum of squares, preserving all within-original covariance.
    z = {k: [] for k in EFFECTS}
    for i in range(n):
        f, r0, r1 = [losses[t, 'D'][i] - losses[t, 'C'][i] for t in TABLES]
        z['F'].append(2*f)
        z['R'].append(r0+r1)
        z['J'].append(r0+r1-2*f)
    stats = {k: _moments(v, 2*scale, widths) for k, v in z.items()}
    return means, stats


def _compare_radius(d, x, y, widths):
    """Sign of d - (sqrt(x) + sqrt(y)), with both squared terms nonnegative."""
    if d < 0:
        return -1
    t = d*d - x - y
    if t < 0:
        return -1
    # t >= 0 allows a second squaring. Compare by exact cross products.
    square, product = t*t, 4*x*y
    a = square.numerator * product.denominator
    b = square.denominator * product.numerator
    widths.record(d, x, y, t, square, product, a, b)
    return (a > b) - (a < b)


def _upper_nano(center, x, y, widths):
    """Tight outward ceiling of 10**9 * (center + sqrt(x) + sqrt(y))."""
    floor_sum = (center*NANO)//1
    for term in (x, y):
        floor_sum += isqrt(term.numerator*NANO*NANO // term.denominator)
    # Adding three floors underestimates the true sum by strictly less than 3.
    for v in range(floor_sum, floor_sum + 4):
        if _compare_radius(Fraction(v, NANO) - center, x, y, widths) >= 0:
            return v
    raise AssertionError('outward rounding failed')


def _interval(center, x, y, widths):
    return dict(center=_ratio(center), lower_nano=-_upper_nano(-center, x, y, widths),
                upper_nano=_upper_nano(center, x, y, widths))


def _contrast(stats, matched, identical, widths):
    """Average the two endpoints, never quadrature or a pooled variance."""
    (m2, v2), (m3, v3) = stats
    center = (m2+m3)/2
    # Half of each 2.75-SE radius contributes to the pooled half-width.
    x, y = ((MULTIPLIER/2)**2 * v for v in (v2, v3))
    result = _interval(center, x, y, widths)
    folds = {}
    for name, (mean, variance) in zip(('2', '3'), stats):
        row = _interval(mean, MULTIPLIER**2 * variance, Fraction(0), widths)
        row['variance'] = _ratio(variance)
        folds[name] = row
    degenerate = v2 == 0 or v3 == 0
    if identical:
        _require(m2 == m3 == v2 == v3 == 0, 'identical maps gave different errors')
    clears = _compare_radius(abs(center), x, y, widths) > 0
    consistent = m2*m3 > 0
    if not matched:
        verdict = 'unavailable'
    elif identical:
        verdict = 'identical'
    elif degenerate:
        verdict = 'unavailable'
    elif abs(center) < MARGIN:
        verdict = 'miss'
    elif not (consistent and clears):
        verdict = 'inconclusive'
    else:
        verdict = 'positive' if center > 0 else 'negative'
    result.update(folds=folds, verdict=verdict, point_ok=center >= MARGIN,
                  fold_reversal=m2*m3 < 0, both_positive=m2 > 0 and m3 > 0,
                  both_negative=m2 < 0 and m3 < 0, zero_variance=degenerate,
                  lower_positive=center > 0 and clears, upper_negative=center < 0 and clears,
                  upper_below_target=matched and (identical or not degenerate) and
                  _compare_radius(MARGIN-center, x, y, widths) > 0)
    return result


def _pack(tables):
    return {t: {k: _ratio(value) for k, value in by_map.items()}
            for t, by_map in tables.items()}


def _residuals(means, q, effects, widths):
    residuals = {}
    for t in TABLES:
        residuals[t] = {k: None if q[k] is None else means[t][k]+q[k]-1 for k in ARMS}
    residuals['reuse'] = {}
    for k in ARMS:
        if q[k] is None:
            residuals['reuse'][k] = None
            continue
        value = (residuals['reuse0'][k]+residuals['reuse1'][k])/2
        _require(value == means['reuse'][k]+q[k]-1, 'inconsistent reuse residual')
        residuals['reuse'][k] = value
        widths.record(*(residuals[t][k] for t in residuals))
    available = q['C'] is not None and q['D'] is not None
    audit = dict(available=available)
    if available:
        d = q['C']-q['D']
        f = residuals['fresh']['D']-residuals['fresh']['C']
        r = residuals['reuse']['D']-residuals['reuse']['C']
        _require(d+f == effects['F'] and d+r == effects['R'] and r-f == effects['J'],
                 'information term did not cancel from J')
        audit.update(Q_C_minus_D=_ratio(d), fresh_error_gap=_ratio(f),
                     reuse_error_gap=_ratio(r), difference=_ratio(r-f))
        widths.record(d, f, r, r-f)
    return _pack(residuals), audit


def assess(predictions, actual, split, pooled_q, budget_ok, *, identical=False):
    """Return aggregate statistics only. split counts originals in fold 2.

    identical must be certified on all inputs and fallback by the caller.
    A missing pooled Q prevents the corresponding residual calculation only.
    """
    _require(len(actual) % 2 == 0 and type(split) is int and 2 <= split <= len(actual)//2-2,
             'need two paired windows per source and at least two sources per fold')
    _require(all(type(v) is int and 0 <= v < 16 for v in actual), 'invalid actual joint codes')
    _require(set(predictions) == set(TABLES) and all(
        set(predictions[t]) == set(ARMS) and all(len(v) == len(actual)
                                                for v in predictions[t].values())
        for t in TABLES), 'missing or misaligned forecasts')
    _require(type(identical) is bool and all(type(budget_ok[k]) is bool for k in ARMS),
             'invalid map audit')
    if identical:
        _require(all(tuple(c) == tuple(d) for t in TABLES for c, d in
                     zip(predictions[t]['C'], predictions[t]['D'])),
                 'different C/D forecasts despite global identity')
    q = {}
    for k in ARMS:
        row = pooled_q[k]
        if row is None:
            q[k] = None
        else:
            _require(len(row) == 2 and all(type(v) is int for v in row)
                     and row[1] > 0 and 0 <= row[0] <= row[1], 'invalid pooled Q')
            q[k] = Fraction(*row)

    widths = _Widths()
    a, stats2 = _panel(predictions, actual, 0, split, widths)
    b, stats3 = _panel(predictions, actual, split, len(actual)//2, widths)
    means = {t: {k: (a[t][k]+b[t][k])/2 for k in ARMS} for t in a}
    changes = {k: means['reuse'][k]-means['fresh'][k] for k in ARMS}
    effects = {key: (stats2[key][0]+stats3[key][0])/2 for key in EFFECTS}
    _require(effects['F'] == means['fresh']['D']-means['fresh']['C']
             and effects['R'] == means['reuse']['D']-means['reuse']['C']
             and effects['J'] == effects['R']-effects['F'] == changes['D']-changes['C'],
             'paired losses inconsistent')
    residuals, audit = _residuals(means, q, effects, widths)
    matched = budget_ok['C'] and budget_ok['D']
    contrasts = {k: _contrast((stats2[k], stats3[k]), matched, identical, widths)
                 for k in EFFECTS}
    return dict(originals={'2': split, '3': len(actual)//2-split}, endpoint_scale=NANO,
                losses=_pack(means), fold_losses={'2': _pack(a), '3': _pack(b)},
                unmatched=[k for k in ARMS if not budget_ok[k]], identical=identical,
                reuse_minus_fresh={k: _ratio(v) for k, v in changes.items()},
                residuals=residuals, residual_checks=audit, contrasts=contrasts,
                fresh_verdict=contrasts['F']['verdict'], max_integer_bits=widths.bits)


def checks():
    """Independent exact examples. Nothing here needs images or a compiled kernel."""
    # One shared fair bit controls all four signs. Every pair sees two outcomes.
    def coin(row):
        nums = _numerators(row)
        return Fraction(nums[0]+nums[15], 12*sum(row)**2)
    _require(coin((1,)+(0,)*15) == 1 and coin((1,)+(0,)*14+(1,)) == Fraction(1, 2),
             'fair coin example')
    row = tuple(range(1, 17))
    for y, num in enumerate(_numerators(row)):
        direct = Fraction(0)
        for a, b in PAIRS:
            for answer in range(4):
                mass = sum(x for k, x in enumerate(row) if _pair(k, a, b) == answer)
                direct += (Fraction(mass, sum(row)) - int(_pair(y, a, b) == answer))**2
        _require(direct == Fraction(num, sum(row)**2), 'Brier enumeration')

    # The fresh per-source gains are [1,-1,0] and [1,0]. Reuse0 reverses
    # them, reuse1 gives zero, so R=-F/2 and J=-3F/2, including covariance.
    labels = [0, 0, 15, 15, 0, 15, 0, 0, 0, 15]
    p, q, flat = (17,)+(1,)*15, (1,)*15+(17,), (1,)*16
    def table(c, d):
        return {k: [x]*len(labels) for k, x in zip(ARMS, (c, d, flat, flat))}
    pred = dict(fresh=table(p, q), reuse0=table(q, p), reuse1=table(q, q))
    info = dict(C=[2, 3], D=[1, 3], H=[0, 1], N0=None)
    ok = dict.fromkeys(ARMS, True)
    result = assess(pred, labels, 3, info, ok)
    f, r, j = [result['contrasts'][k] for k in EFFECTS]
    _require(f['center'] == [1, 4] and r['center'] == [-1, 8] and j['center'] == [-3, 8]
             and f['folds']['2']['variance'] == [1, 3] and f['folds']['3']['variance'] == [1, 4]
             and j['folds']['2']['variance'] == [3, 4] and j['folds']['3']['variance'] == [9, 16],
             'paired variance or direction weights')
    _require(result['residual_checks']['fresh_error_gap'] == [-1, 12]
             and result['residual_checks']['difference'] == [-3, 8]
             and result['residuals']['fresh']['H'] == [-1, 4]
             and result['residuals']['fresh']['N0'] is None, 'signed residual decomposition')
    same = {t: table(p, p) for t in TABLES}
    _require(assess(same, labels, 3, dict(info, C=None), ok)['fresh_verdict'] == 'unavailable'
             and assess(same, labels, 3, dict(info, C=info['D']), ok,
                        identical=True)['fresh_verdict'] == 'identical', 'identity gate')

    widths = _Widths()
    just_inside = MARGIN - Fraction(1, 10**12)
    def test(x, y, radius, matched=True):
        v = (radius/MULTIPLIER)**2
        return _contrast(((x, v), (y, v)), matched, False, widths)
    exact = test(MARGIN, MARGIN, MARGIN)
    tiny = test(MARGIN, MARGIN, just_inside)
    _require(exact['verdict'] == 'inconclusive' and exact['lower_nano'] == 0
             and tiny['verdict'] == 'positive' and tiny['lower_nano'] == 0
             and tiny['upper_nano'] == 2000000, 'strict confidence before rounding')
    _require(test(-MARGIN, -MARGIN, just_inside)['verdict'] == 'negative'
             and test(-MARGIN, 3*MARGIN, just_inside)['verdict'] == 'inconclusive'
             and test(just_inside, just_inside, just_inside)['verdict'] == 'miss'
             and test(MARGIN, MARGIN, just_inside, False)['verdict'] == 'unavailable',
             'sign, size or budget threshold')
    _require(_upper_nano(Fraction(0), Fraction(1, 2), Fraction(0), widths) == 707106782
             and _compare_radius(Fraction(5, 6), Fraction(1, 4), Fraction(1, 9), widths) == 0,
             'outward square root or unequal radii')
