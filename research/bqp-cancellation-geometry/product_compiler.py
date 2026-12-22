"""An exact terminal for a Boolean product of two quadratics plus a quadratic."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations

from bqp_experiment_v5 import bitlist, toggle
from function_compiler import Unsupported
from joint_compiler import _slices
from parity_sets import basis, find_parities, sliced_sum
from cancellation_budget import cancellation_plan
from predictive_compiler import quadratic_sum


def multiply(a, b):
    out = set()
    for x in a:
        for y in b:
            toggle(out, x | y)
    return frozenset(out)


def _part(p, d):
    return frozenset(m for m in p if m.bit_count() == d)


def _insert(rows, row):
    while row:
        j = row.bit_length()-1
        if j not in rows:
            rows[j] = row
            return
        row ^= rows[j]


def _nullspace(rows, n):
    pivots = sorted(rows.items())
    for j in range(n):
        if j not in rows:
            v = 1 << j
            for i, row in pivots:
                if (v & row).bit_count() & 1:
                    v |= 1 << i
            yield v


def _annihilators(top, degree, stats, row_cap):
    """Kernel of C -> C wedge top. For pairs stop early at nullity <= 2.

    An early stop gives a superset of the true kernel. The final identity
    test is required even if the kernel happens to have dimension two.
    """
    support = 0
    for m in top:
        support |= m
    bits = tuple(bitlist(support))
    indexes = {sum(p): i for i, p in enumerate(combinations(bits, degree))}
    rows = {}
    # Spread the first equations over the support instead of repeatedly
    # anchoring the first pair. This ordering does not change completeness.
    covered, first, rest = 0, [], []
    for m in sorted(top):
        if not m & covered:
            first.append(m)
            covered |= m
        else:
            rest.append(m)
    for witness in first + rest:
        outside = tuple(bitlist(support ^ witness))
        for chosen in combinations(outside, degree):
            if row_cap is not None and stats['wedge rows'] >= row_cap:
                raise Unsupported('wedge row limit')
            stats['wedge rows'] += 1
            full = witness | sum(chosen)
            row = 0
            for sub in combinations(bitlist(full), degree):
                mon = sum(sub)
                if (full ^ mon) in top:
                    row |= 1 << indexes[mon]
            _insert(rows, row)
            if len(rows) == len(indexes):
                return (), ()
            if degree == 2 and len(indexes)-len(rows) <= 2:
                return tuple(indexes), tuple(_nullspace(rows, len(indexes)))
    return tuple(indexes), tuple(_nullspace(rows, len(indexes)))


def _decode(indexes, masks, label):
    v = 0
    for x in bitlist(label):
        v ^= masks[x.bit_length()-1]
    return frozenset(indexes[x.bit_length()-1] for x in bitlist(v))


def _lift(live, p, a, b):
    """Find linear corrections to square-free quadratic parts a,b."""
    ab = multiply(a, b)
    if _part(ab, 4) != _part(p, 4):
        return None
    # The cubic discrepancy must be l*b + m*a at degree three.
    pivots = {}
    for i, part in enumerate((b, a)):
        for bit in bitlist(live):
            terms = {bit | x for x in part if not x & bit}
            left, right = (bit, 0) if i == 0 else (0, bit)
            while terms:
                pivot = max(terms)
                if pivot not in pivots:
                    pivots[pivot] = terms, left, right
                    break
                other, u, v = pivots[pivot]
                terms ^= other
                left ^= u
                right ^= v
    target = set(_part(p ^ ab, 3))
    left = right = 0
    while target:
        pivot = max(target)
        if pivot not in pivots:
            return None
        other, u, v = pivots[pivot]
        target ^= other
        left ^= u
        right ^= v
    a = a | frozenset(bitlist(left))
    b = b | frozenset(bitlist(right))
    r = p ^ multiply(a, b)
    if any(m.bit_count() > 2 for m in r):
        return None
    return a, b, r


def _cubic(live, p, stats, probes, approximate):
    """Return a center and radius in units of unnormalized signed counts."""
    if any(m.bit_count() > 3 for m in p):
        raise ValueError('expected degree at most three')
    report = find_parities(p, 3, probes=probes)
    stats['cubic probes'] += report.stats.get('probes', 0)
    forms = report.forms
    if forms is None:
        if not approximate:
            return None
        try:
            plan = cancellation_plan(p, F(1, 64), tests=probes)
        except Unsupported:
            stats['cubic probes'] += probes
            return None
        stats['cubic probes'] += plan.tests
        forms = plan.forms
        if forms is None:
            stats['bounded cubics'] += 1
            return 0, F(1 << live.bit_count(), 8)
        if probes is not None and (1 << len(forms)) > probes:
            stats['sum stops'] += 1
            return None
    stats['product sums'] += 1 << len(forms)
    return sliced_sum(live, p, forms), 0


def _slice_cubics(live, p, forms, stats, probes, approximate):
    layer = [(live, p)]
    for form in forms:
        layer = [child for v, f in layer for child in _slices(v, f, form)]
    total = radius = 0
    for v, f in layer:
        result = _cubic(v, f, stats, probes, approximate)
        if result is None:
            return None
        total += result[0]
        radius += result[1]
    return total, radius


def _four(live, a, b, r, stats, probes):
    total = radius = 0
    for f, coefficient in ((r, 1), (r ^ a, 1), (r ^ b, 1), (r ^ a ^ b, -1)):
        result = _cubic(live, f, stats, probes, True)
        if result is None:
            return None
        total += coefficient*result[0]
        radius += result[1]
    return F(total, 2), F(radius, 2)


def evaluate(live, poly, *, stats=None, row_cap=250000, pair_cap=8192, probes=10000,
             approximate=False):
    """Return signed count (center, radius) or None. Bias radius <= 1/4."""
    if stats is None:
        stats = Counter()
    p = frozenset(poly)
    if live < 0 or any(m < 0 or m & ~live or m.bit_count() > 4 for m in p):
        raise ValueError('expected a degree <= 4 phase on live bits')
    for cap in (row_cap, pair_cap, probes):
        if cap is not None and (type(cap) is not int or cap < 0):
            raise ValueError('limits must be nonnegative integers or None')
    top = _part(p, 4)
    if not top:
        return _cubic(live, p, stats, probes, approximate)
    try:
        idx, kernel = _annihilators(top, 1, stats, row_cap)
        if kernel:
            stats['linear factors'] += 1
            cut = sum(_decode(idx, kernel, 1))
            return _slice_cubics(live, p, (cut,), stats, probes, approximate)
        idx, kernel = _annihilators(top, 2, stats, row_cap)
    except Unsupported:
        stats['row stops'] += 1
        return None
    k = len(kernel)
    stats['candidate dimension'] = max(stats['candidate dimension'], k)
    if k < 2:
        return None
    if k > 6:
        # If the top form uses at most eight independent directions,
        # cut at most five to leave a cubic on every slice.
        dual = {}
        for m in top:
            for b in bitlist(m):
                dual[m ^ b] = dual.get(m ^ b, 0) ^ b
        active = basis(dual.values())
        if len(active) <= 8:
            stats['small support'] += 1
            return _slice_cubics(live, p, active[:-3], stats, probes, approximate)
    # Enumerate each two-plane once. Changing the two-factor basis only
    # adds terms of degree <= 2 to a Boolean product of quadratics.
    assert k <= 276
    backup = None
    for i in range(1, 1 << k):
        a = _decode(idx, kernel, i)
        for j in range(i+1, 1 << k):
            if (i ^ j) < j:
                continue
            if pair_cap is not None and stats['factor planes'] >= pair_cap:
                stats['plane stops'] += 1
                return _four(live, *backup, stats, probes) if backup else None
            stats['factor planes'] += 1
            b = _decode(idx, kernel, j)
            factors = _lift(live, p, a, b)
            if factors is None:
                if approximate and backup is None:
                    r = p ^ multiply(a, b)
                    if not _part(r, 4):
                        backup = a, b, r
                continue
            a, b, r = factors
            stats['verified products'] += 1
            stats['product sums'] += 4
            z = (quadratic_sum(live, r) + quadratic_sum(live, r ^ a)
                 + quadratic_sum(live, r ^ b) - quadratic_sum(live, r ^ a ^ b))
            assert z % 2 == 0
            return z//2, 0
    return _four(live, *backup, stats, probes) if backup else None


def count(live, poly, **options):
    """Exact signed count, or None if the bounded pass declines."""
    result = evaluate(live, poly, approximate=False, **options)
    return None if result is None else result[0]


def terminal(node, stats):
    if node.checks or not node.excess:
        return None
    stats['product attempts'] += 1
    local = Counter()
    result = evaluate(node.live, node.phase, approximate=node.d <= 0, stats=local)
    stats.update(local)
    if result is None:
        return None
    z, radius = result
    scale = F(2)**(node.d-node.live.bit_count())
    assert scale*radius <= F(1, 4)
    return scale*(z-radius), scale*(z+radius)


def solve(circuit, output=0, **options):
    """Run the existing compiler with the new optional terminal enabled."""
    from rewrite_budget import solve as run
    return run(circuit, output, product_terminal=True, **options)
