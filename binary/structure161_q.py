"""161. Score fixed partitions without fitted answers.

One observation is an original. Both halves, all questions and both maps
lose that same observation in a deletion. All public fractions are [num, den].
"""

from fractions import Fraction
from itertools import combinations
from math import isqrt, lcm
from time import perf_counter_ns


MAPS = ('C', 'D', 'H', 'N0')
PAIRS = (('C', 'D'), ('C', 'H'), ('H', 'D'), ('C', 'N0'))
TARGET = Fraction(1, 1000)
UNIT = 10**9
# Index each of the six four-way answers in one 24-cell histogram.
BINS = tuple(tuple(4*j + ((v >> a) & 1) + 2*((v >> b) & 1)
                   for j, (a, b) in enumerate(combinations(range(4), 2)))
             for v in range(16))


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _ratio(x):
    return None if x is None else [x.numerator, x.denominator]


def _diff(a, b):
    return None if a is None or b is None else a-b


def _panel(route, actual, picks):
    """Sum the six ordered hit counts before dividing by a cell's m-1."""
    n = len(picks)
    cells = [{}, {}]
    for j, (r, y) in enumerate(zip(route, actual, strict=True)):
        half = cells[(j & 1) ^ picks[j // 2]]
        if r not in half:
            half[r] = [0]*24
        row = half[r]
        for k in BINS[y]:
            row[k] += 1
    coverage = []
    total = Fraction(0)
    for half in cells:
        sizes = []
        for r, row in half.items():
            m = sum(row[:4])
            _check(all(sum(row[j:j+4]) == m for j in range(4, 24, 4)), 'unequal margins')
            t = sum(c*(c-1) for c in row)
            half[r] = (m, t, row)
            sizes.append(m)
            if m > 1:
                total += Fraction(t, m-1)
        _check(sum(sizes) == n, 'half coverage')
        coverage.append(dict(occupied=len(sizes), minimum=min(sizes), singletons=sizes.count(1),
                             twos=sizes.count(2), fallback=half[16][0] if 16 in half else 0))
    minimum = min(h['minimum'] for h in coverage)
    q = total/(12*n) if minimum >= 2 else None
    _check(q is None or 0 <= q <= 1, 'invalid collision score')
    return q, dict(originals=n, halves=coverage, minimum=minimum), cells


def _delete(route, actual, picks, panel):
    """One common integer scale for every possible paired deletion of this map."""
    q, coverage, cells = panel
    if coverage['minimum'] < 3:
        return None
    n = len(picks)
    scale = lcm(*(d for half in cells for m, t, row in half.values() for d in (m-1, m-2)))
    before = sum(t*(scale//(m-1)) for half in cells for m, t, row in half.values())
    _check(before == 12*n*scale*q, 'collision and deletion scales disagree')
    values = [before]*n
    cache = {}
    for j, (r, y) in enumerate(zip(route, actual, strict=True)):
        i = j//2
        h = (j & 1) ^ picks[i]
        key = (h, r, y)
        if key not in cache:
            m, t, row = cells[h][r]
            reduced = t - 2*sum(row[k]-1 for k in BINS[y])
            _check(0 <= reduced <= 6*(m-1)*(m-2), 'invalid reduced hit count')
            cache[key] = reduced*(scale//(m-2)) - t*(scale//(m-1))
        values[i] += cache[key]
    den = 12*(n-1)*scale
    # A hit in a cell of size m survives m-2 of the m within-cell deletions.
    # Thus the average of the leave-one-out estimates equals the full Q.
    _check(0 <= min(values) <= max(values) <= den and sum(values) == n*den*q,
           'paired deletion mean mismatch')
    return values, den


def _variance(x, b, d):
    if x is None or b is None:
        return None, 0
    n = len(x[0])
    den = lcm(x[1], b[1])
    a, c = den//x[1], den//b[1]
    total = squares = 0
    for u, v in zip(x[0], b[0], strict=True):
        z = a*u - c*v
        total += z
        squares += z*z
    _check(total == n*den*d, 'unpaired contrast')
    # (n-1)/n times the centered sum of squares, with common denominator den.
    num = (n-1)*(n*squares - total*total)
    div = (n*den)**2
    _check(num >= 0, 'negative jackknife variance')
    return Fraction(num, div), max(num, div).bit_length()


def _bounds(d, v):
    """Exact floor of the lower and ceiling of the upper endpoint in billionths."""
    center = UNIT*d.numerator
    q = d.denominator
    num, div = 25*v.numerator*(UNIT*q)**2, 4*v.denominator
    radius = isqrt(num//div)
    if radius*radius*div < num:
        radius += 1
    return [(center-radius)//q, -((-center-radius)//q)], max(num, radius*radius*div, div).bit_length()


def _clears(gap, v):
    return gap > 0 and 4*gap*gap > 25*v


def _rank(permutations, x, b, d):
    record = permutations[x+'_'+b]
    e, observed = record['e'], record['observed']
    if d is None:
        _check(e is None and observed is None, 'shuffle score for singleton')
        return None
    _check(type(e) is int and 0 <= e <= 7999 and
           isinstance(observed, (tuple, list)) and len(observed) == 2 and
           all(type(i) is int for i in observed) and observed[1] > 0 and
           Fraction(*observed) == d, 'shuffle observation disagrees with Q')
    _check(not record.get('all_tied') or e == 7999, 'bad tied rank')
    return e


def _decision(x, b, d, folds, v, ranks, short, identical):
    """All eligibility checks precede all claims, even exact map identity."""
    missing = ['short_'+k for k in short]
    missing += ['fold_'+f for f, value in folds.items() if value is None]
    if d is None:
        missing.append('pooled')
    if v is None:
        missing.append('deletion')
    if identical:
        _check(all(value in (None, 0) for value in (d, v, *folds.values())) and
               all(e in (None, 7999) for e in ranks), 'identical partitions differ')
    infer = v is not None and (v > 0 or identical)
    interval, bits = _bounds(d, v) if infer else (None, 0)
    signs = {k: None if a is None else (a > 0)-(a < 0) for k, a in folds.items()}
    noise = [None if e is None else e <= 49 for e in ranks]

    def verdict(sign, passes):
        if missing:
            return 'unavailable'
        if sign*d < TARGET:
            return 'miss'
        if infer and _clears(sign*d, v) and all(s == sign for s in signs.values()) and passes:
            return 'pass'
        return 'inconclusive'

    forward, reverse = verdict(1, noise[0]), verdict(-1, noise[1])
    valid = not missing and infer
    return dict(d=_ratio(d), folds={k: _ratio(a) for k, a in folds.items()}, signs=signs,
                V=_ratio(v), interval_per_billion=interval, missing=missing,
                identical=identical, degenerate=(v == 0 and not identical),
                shuffle_pass=noise[0], reverse_shuffle_pass=noise[1],
                verdict=forward, reverse_verdict=reverse,
                supported=x if forward == 'pass' else b if reverse == 'pass' else None,
                little_difference=(identical or _clears(TARGET-abs(d), v)) if valid else None,
                upper_below_target=_clears(TARGET-d, v) if valid else None,
                lower_above_negative_target=_clears(TARGET+d, v) if valid else None), bits


def _same(left, right):
    pairs = set(zip(left, right, strict=True))
    return len(pairs) == len(set(left)) == len(set(right))


def assess(routes, actual, picks, split, permutations, budget_ok, identical):
    """Fold 2 then 3, interleaved left/right. Identities come from the full maps."""
    start = perf_counter_ns()
    n = len(picks)
    _check(type(split) is int and 0 < split < n and len(actual) == 2*n and
           all(type(y) is int and 0 <= y < 16 for y in actual) and
           all(type(p) is int and p in (0, 1) for p in picks), 'bad evaluation inputs')
    _check(set(routes) == set(MAPS) == set(budget_ok) and
           all(type(budget_ok[k]) is bool and len(route) == 2*n and
               all(type(r) is int and 0 <= r <= 16 for r in route)
               for k, route in routes.items()), 'bad routes or budgets')
    for a, b in identical:
        _check((b, a) in identical and _same(routes[a], routes[b]), 'identity mismatch')
    scores, coverage, stars, excess = {}, {}, {}, {}
    panels = {}
    for name, lo, hi in (('pooled', 0, n), ('2', 0, split), ('3', split, n)):
        section = slice(2*lo, 2*hi)
        labels, bits = actual[section], picks[lo:hi]
        star = _panel([0]*len(labels), labels, bits)[0]
        stars[name] = _ratio(star)
        scores[name], coverage[name], excess[name] = {}, {}, {}
        for key in MAPS:
            panel = _panel(routes[key][section], labels, bits)
            if name == 'pooled':
                panels[key] = panel
            scores[name][key], coverage[name][key] = panel[:2]
            excess[name][key] = _ratio(_diff(panel[0], star))

    tick = perf_counter_ns()
    deletions = {k: _delete(routes[k], actual, picks, panels[k]) for k in MAPS}
    contrasts = {}
    width = max((r[1].bit_length() for r in deletions.values() if r), default=0)
    for a, b in PAIRS:
        d = _diff(scores['pooled'][a], scores['pooled'][b])
        folds = {f: _diff(scores[f][a], scores[f][b]) for f in ('2', '3')}
        ranks = (_rank(permutations, a, b, d),
                 _rank(permutations, b, a, None if d is None else -d))
        v, work = _variance(deletions[a], deletions[b], d)
        short = [k for k in (a, b) if not budget_ok[k]]
        record, rounding = _decision(a, b, d, folds, v, ranks, short, (a, b) in identical)
        width = max(width, work, rounding)
        contrasts[a+'_'+b] = record
    for row in scores.values():
        for k, q in row.items():
            row[k] = _ratio(q)
            if q is not None:
                width = max(width, q.denominator.bit_length())
    return dict(primary=contrasts['C_D']['verdict'], pooled=scores.pop('pooled'), folds=scores,
                q_star=stars, excess=excess, coverage=coverage, contrasts=contrasts,
                max_integer_bits=width, elapsed_ns=dict(scoring=tick-start,
                                                       deletions=perf_counter_ns()-tick))


def _ordered(route, actual, picks):
    """Independent tiny reference. Match signs directly, without histograms."""
    result = Fraction(0)
    for half in (0, 1):
        slots = [2*i+(p ^ half) for i, p in enumerate(picks)]
        for i in slots:
            others = [j for j in slots if j != i and route[j] == route[i]]
            if not others:
                return None
            hits = 0
            for j in others:
                equal = 4 - (actual[i] ^ actual[j]).bit_count()
                hits += equal*(equal-1)//2
            result += Fraction(hits, len(others))
    return result/(12*len(picks))


def _check_decisions():
    tiny = Fraction(1, 10**16)
    edge = 4*TARGET**2/25

    def call(d=TARGET, v=edge-tiny, fold=1, e=49, same=False, short=False):
        return _decision('C', 'D', d, {'2': d, '3': fold}, v, (e, e),
                         ['D'] if short else [], same)[0]

    _check(call()['verdict'] == 'pass' and call()['interval_per_billion'][0] == 0,
           'unrounded lower bound and inclusive target')
    _check(call(TARGET-tiny)['verdict'] == 'miss' and
           call(v=edge)['verdict'] == call(v=edge+tiny)['verdict'] == 'inconclusive',
           'point or interval boundary')
    _check(call(e=50)['verdict'] == call(e=7999)['verdict'] == 'inconclusive' and
           call(fold=0)['verdict'] == call(fold=-1)['verdict'] == 'inconclusive',
           'rank or fold signs')
    reverse = call(-TARGET, fold=-1)
    _check(reverse['supported'] == 'D' and reverse['reverse_verdict'] == 'pass' and
           reverse['verdict'] == 'miss' and call(-TARGET, fold=-1, e=50)['supported'] is None,
           'reverse decision')
    _check(call(v=0)['verdict'] == 'inconclusive' and
           call(0, 0, 0, 7999)['little_difference'] is None and
           call(0, 0, 0, 7999, True)['little_difference'], 'zero variance or identity')
    for d in (Fraction(0), TARGET/3, -TARGET/3):
        touch = 4*(TARGET-abs(d))**2/25
        _check(not call(d, touch)['little_difference'] and
               not call(d, touch+tiny)['little_difference'] and
               call(d, touch-tiny)['little_difference'], 'strict interval inclusion')
    _check(call(0, edge)['interval_per_billion'] == [-10**6, 10**6] and
           _bounds(Fraction(-1, 3), Fraction(0))[0] == [-333333334, -333333333] and
           _bounds(Fraction(0), Fraction(8, 25*UNIT**2))[0] == [-2, 2],
           'round endpoints outward')
    for d in (TARGET*2, -TARGET, Fraction(0)):
        for row in (call(d, fold=None), call(d, v=None), call(d, short=True)):
            _check(row['verdict'] == row['reverse_verdict'] == 'unavailable'
                   and row['little_difference'] is None, 'availability precedence')
    _check(call(0, 0, None, 7999, True)['verdict'] == 'unavailable', 'R1 before identity')


def _check_examples():
    # An independent fair bit has the same Q under every map. Its expected
    # Brier loss rises by 1/2 when forced to a fixed one-hot answer.
    def coin(p):
        return sum((p-y)**2 + ((1-p)-(1-y))**2 for y in (0, 1))/2
    half = Fraction(1, 2)
    _check(coin(Fraction(1))-coin(half) == 2*half**2 == half, 'coin example')
    # Parity determines a different joint law, invisible to every pair.
    for parity in (0, 1):
        answers = [v for v in range(16) if v.bit_count() % 2 == parity]
        hits = [k for v in answers for k in BINS[v]]
        _check([hits.count(j) for j in range(24)] == [2]*24, 'parity leakage')
    # A signal conditional on s need not yield a better standalone partition.
    signs = (-1, 1)
    p = {(s, t): Fraction(4+2*s+t, 8) for s in signs for t in signs}

    def binary_q(axis):
        probs = [sum(r for st, r in p.items() if st[axis] == v)/2 for v in signs]
        return sum(r*r + (1-r)**2 for r in probs)/2

    _check(all(p[s, 1]-p[s, -1] == Fraction(1, 4) for s in signs)
           and binary_q(1)-binary_q(0) == Fraction(-3, 32), 'conditional counterexample')


def checks():
    """Synthetic only. The earlier forecast-based scorer is a test oracle here."""
    from context160_score import _collision

    _check_decisions()
    _check_examples()
    c = [0]*8 + [16]*8
    d = [2]*4 + [3]*4 + [2]*4 + [3]*4
    labels = [0]*8 + [15]*8
    bits = [0, 1, 1, 1, 1, 0, 1, 0]
    star = [0]*16
    for r, q in ((c, 1), (d, Fraction(1, 3)), (star, Fraction(3, 7))):
        _check(_panel(r, labels, bits)[0] == _ordered(r, labels, bits) == q,
               'eight-original ordered example')
    _check(_panel(c, [7]*16, bits)[0] == 1 and
           _panel(star, [0, 15]*8, [0]*8)[0] == 1 and
           _panel(star, [0, 15]*8, [0, 1]*4)[0] == Fraction(3, 7),
           'constant or opposite sides')
    # Unequal cell counts and different sibling routes stress paired removal.
    p = [1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0]
    y = [((j*j+3*j+1) ^ (j//5)) % 16 for j in range(24)]
    x = [16 if j % 5 < 2 else 6 for j in range(24)]
    b = [j//8 for j in range(24)]
    deletions = []
    literal = []
    for route in (x, b):
        panel = _panel(route, y, p)
        _check(panel[0] == _ordered(route, y, p), 'histogram differs from ordered matches')
        references = [_collision(route, {r: row for r in set(route)}, y, p)
                      for row in ((1,)*16, (1,)*15+(100,))]
        _check(references[0]['Q'] == references[1]['Q'] == _ratio(panel[0]) and
               references[0]['B'] != references[1]['B'], '160 forecast independence')
        deletion = _delete(route, y, p, panel)
        deletions.append(deletion)
        removed = []
        for i in range(len(p)):
            sl = lambda a: a[:2*i] + a[2*i+2:]
            removed.append(_ordered(sl(route), sl(y), p[:i]+p[i+1:]))
            _check(removed[-1] == Fraction(deletion[0][i], deletion[1]), 'literal deletion')
        literal.append(removed)
    diffs = [u-v for u, v in zip(*literal)]
    mean = sum(diffs)/len(p)
    expected = Fraction(len(p)-1, len(p))*sum((z-mean)**2 for z in diffs)
    _check(expected > 0 and expected == _variance(*deletions, mean)[0], 'jackknife pairing')

    def fixture(route, identity=False, short=False, corrupt=False):
        routes = dict(C=route, D=d, H=c, N0=star)
        q = {k: _ordered(r, labels, bits) for k, r in routes.items()}
        perms = {}
        for a, b in PAIRS:
            for u, v in ((a, b), (b, a)):
                delta = _diff(q[u], q[v])
                perms[u+'_'+v] = dict(e=None if delta is None else 7999, observed=_ratio(delta))
        if corrupt:
            perms['D_C']['observed'] = [1, 1]
        return assess(routes, labels, bits, 4, perms, {k: k != 'C' or not short for k in MAPS},
                      {('C', 'D'), ('D', 'C')} if identity else set())

    renamed = [9-r for r in d]
    equal = fixture(renamed, True)
    _check(equal['primary'] == 'miss' and equal['contrasts']['C_D']['little_difference']
           and fixture(renamed)['contrasts']['C_D']['little_difference'] is None and
           fixture(renamed, True, True)['primary'] == 'unavailable', 'identity and budget')
    _check(equal['q_star']['pooled'] == [3, 7] and equal['excess']['pooled']['D'] == [-2, 21]
           and equal['pooled']['D'] == [1, 3] and equal['folds']['2']['D'] == [1, 1],
           'pooled cross-fold matches or negative excess')
    for count in (1, 2, 3):
        # A fallback cell wholly within fold 2. Three is available in both
        # pooled halves, but leaves a singleton regular cell in fold 2.
        result = fixture([16]*(2*count) + [0]*(16-2*count))
        row = result['contrasts']['C_D']
        _check(result['primary'] == 'unavailable' and (row['V'] is None) == (count < 3)
               and (row['d'] is None) == (count == 1)
               and (row['folds']['2'] is None) == (count != 2), 'R1 cell support')
    try:
        fixture(c, corrupt=True)
    except ValueError:
        return
    raise AssertionError('accepted a wrong reverse shuffle statistic')
