"""Remove a bounded number of hidden quadratic products from a quartic phase."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations

from bqp_experiment_v5 import bitlist
from function_compiler import Unsupported
from parity_sets import basis
from product_compiler import multiply
from quartic_controls import _top, evaluate, pair_ranks


def _rank(edges):
    rows = {}
    for m in edges:
        i, j = bitlist(m)
        rows[i] = rows.get(i, 0) ^ j
        rows[j] = rows.get(j, 0) ^ i
    return len(basis(rows.values()))


def _columns(top):
    out = {}
    for m in sorted(top):
        for i, j in combinations(bitlist(m), 2):
            out.setdefault(i | j, set()).add(m ^ i ^ j)
    return tuple((pair, frozenset(out[pair])) for pair in sorted(out))


def _span(polys):
    out = [frozenset()]
    for p in polys:
        out.extend([q ^ p for q in out])
    return out


def peel(poly, k=1, *, trials=10000):
    """Return exact product list, residual phase, stats. No input decomposition required."""
    poly = frozenset(poly)
    if type(k) is not int or k < 0 or any(m < 0 or m.bit_count() > 4 for m in poly):
        raise ValueError('expected nonnegative product parameter and degree <= 4')
    if trials is not None and (type(trials) is not int or trials < 0):
        raise ValueError('expected nonnegative trial cap or None')
    cols = _columns(_top(poly))
    initial = max((_rank(p) for _, p in cols), default=0)
    stats = Counter({'input rank': initial})
    best = (initial, 0), (), poly

    def tick():
        if trials is not None and stats['trials'] >= trials:
            raise Unsupported('quadratic discovery cap')
        stats['trials'] += 1

    def distance(a, b):
        stats['rank comparisons'] += 1
        return _rank(a ^ b)

    # A failed radius is discarded in full. A larger radius can reduce the
    # dictionary enough to make exhaustive correction independent of input size.
    radius = 0
    while True:
        qs = []
        span = _span(qs)
        for _, col in cols:
            if any(distance(col, row) <= radius for row in span):
                continue
            if len(qs) == 2*k:
                break
            qs.append(col)
            span = _span(qs)
        else:
            break
        radius = max(1, 2*radius)
    stats['radius'] = radius
    stats['dictionary'] = len(qs)
    while qs:
        tick()
        span = _span(qs)
        # Each pair of input positions contributes one coefficient to each
        # decoded quadratic. Missing columns are zero and decode to zero.
        decoded = [set() for _ in qs]
        for pair, col in cols:
            label = min(range(len(span)), key=lambda i: distance(col, span[i]))
            for b in bitlist(label):
                decoded[b.bit_length()-1].add(pair)
        choices = list(combinations(range(len(qs)), 2))
        for mask in range(1 << len(choices)):
            tick()
            factors = list(map(frozenset, decoded))
            for b in bitlist(mask):
                i, j = choices[b.bit_length()-1]
                factors[i] ^= qs[j]
            products = tuple((a, b) for a, b in zip(qs, factors) if b and a != b)
            residual = poly
            for a, b in products:
                residual ^= multiply(a, b)
            r = max(pair_ranks(residual).values(), default=0)
            if (r, len(products)) < best[0]:
                best = (r, len(products)), products, residual
            if not r:
                break
        if best[0][0] == 0:
            break
        weak = min(range(1, len(span)), key=lambda i: _rank(span[i]))
        qs.pop(weak.bit_length()-1)
        stats['discarded'] += 1
    (r, _), products, residual = best
    stats['residual rank'] = r
    stats['products'] = len(products)
    return products, residual, dict(stats)


def evaluate_products(live, poly, d=0, *, k=1, trials=10000, terms=256, **options):
    """Enclose a scaled bias. Underlying limits apply per signed summand."""
    poly = frozenset(poly)
    if type(d) is not int or live < 0 or any(m < 0 or m & ~live for m in poly):
        raise ValueError('expected an integer exponent and phase on live bits')
    if terms is not None and (type(terms) is not int or terms < 0):
        raise ValueError('expected a nonnegative term limit or None')
    try:
        products, residual, info = peel(poly, k, trials=trials)
    except Unsupported as exc:
        return dict(reason=str(exc))
    t = len(products)
    if terms is not None and 4**t > terms:
        return dict(reason='signed term cap', discovery=info)
    stats = Counter()
    lo = hi = F(0)
    for index in range(4**t):
        p, negative = residual, False
        for i, (a, b) in enumerate(products):
            pair = (index >> (2*i)) & 3
            if pair & 1:
                p ^= a
            if pair & 2:
                p ^= b
            if pair == 3:
                negative = not negative
        result = evaluate(live, p, d+t, **options)
        stats.update(result['stats'])
        if 'sign' not in result:
            return dict(reason=result['reason'], discovery=info, stats=dict(stats))
        a, b = result['sign']
        if negative:
            a, b = -b, -a
        lo += a
        hi += b
    sign = lo/4**t, hi/4**t
    assert sign[1]-sign[0] <= F(1, 2)
    return dict(sign=sign, discovery=info, stats=dict(stats), terms=4**t)
