"""Minimum quadratic features and a bias bound for networks on disjoint bit pairs."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F

from bqp_experiment_v5 import bitlist
from function_compiler import Unsupported
from predictive_compiler import forecast, quadratic_sum
from rewrite_budget import declare, inline


def bias_bound(rank):
    """Upper bound on absolute *unscaled* bias."""
    if type(rank) is not int or rank < 0 or rank % 2:
        raise ValueError('expected nonnegative even rank')
    a = b = F(1)
    for _ in range(rank//2):
        a, b = b, (a+6*b)/8
    return b


@dataclass(frozen=True)
class Plan:
    live: int
    pairs: tuple
    factors: tuple
    remainder: frozenset
    columns: int

    @property
    def rank(self):
        return 2*len(self.factors)

    def count(self):
        """Exact raw signed count. The caller prices 2**rank sums first."""
        def visit(i, poly):
            if i == len(self.factors):
                return quadratic_sum(self.live, poly)
            a, b = self.factors[i]
            return (visit(i+1, poly) + visit(i+1, poly ^ a)
                    + visit(i+1, poly ^ b) - visit(i+1, poly ^ a ^ b))

        z = visit(0, self.remainder)
        scale = 1 << len(self.factors)
        assert z % scale == 0
        return z//scale


def factored(live, products, remainder=()):
    """Products of XORs of disjoint pair monomials. Reuse between factors is allowed.

    Each factor is a set of two-bit masks. Each product is a pair of factors.
    Query one polar column at a time without expanding their cross products.
    """
    products = tuple((frozenset(a), frozenset(b)) for a, b in products)
    remainder = frozenset(remainder)
    if live < 0 or any(m < 0 or m & ~live or m.bit_count() > 2 for m in remainder):
        raise ValueError('invalid quadratic remainder')
    pairs = tuple(sorted({m for product in products for part in product for m in part}))
    seen = 0
    for m in pairs:
        if m < 0 or m.bit_count() != 2 or m & ~live or m & seen:
            raise ValueError('expected disjoint live pairs')
        seen |= m
    labels = {m: 1 << i for i, m in enumerate(pairs)}

    def encode(part):
        return sum(labels[m] for m in part)

    def decode(mask):
        return frozenset(pairs[b.bit_length()-1] for b in bitlist(mask))

    residual = [(encode(a), encode(b)) for a, b in products]
    columns = 0

    def column(i):
        nonlocal columns
        columns += 1
        v = 0
        for a, b in residual:
            if a & i:
                v ^= b
            if b & i:
                v ^= a
        return v

    factors = []
    active = (1 << len(pairs))-1
    while active:
        i = active & -active
        active ^= i
        u = column(i)
        if not u:
            continue
        assert u & ~active == 0
        j = u & -u
        v = column(j)
        assert v & i
        active ^= j
        residual.append((u, v))
        factors.append((decode(u), decode(v)))
    # The remaining polar matrix is zero. The linear part on the pair
    # coordinates consists of diagonal occurrences from all products.
    diag = 0
    for a, b in residual:
        diag ^= a & b
    return Plan(live, pairs, tuple(factors), remainder ^ decode(diag), columns)


def discover(live, poly):
    """Recognize the class in explicit coefficients. Return None outside it."""
    poly = frozenset(poly)
    if live < 0 or any(m < 0 or m & ~live for m in poly):
        raise ValueError('phase outside live bits')
    if any(m.bit_count() not in (0, 1, 2, 4) for m in poly):
        return None
    top = [m for m in poly if m.bit_count() == 4]
    occurrences = {}
    for i, m in enumerate(top):
        for b in bitlist(m):
            occurrences.setdefault(b, []).append(i)
    groups = {}
    for b, indices in occurrences.items():
        groups.setdefault(tuple(indices), []).append(b)
    edges = [[] for _ in top]
    for indices, bits in groups.items():
        if len(bits) % 2:
            return None
        for a, b in zip(bits[::2], bits[1::2]):
            for i in indices:
                edges[i].append((a | b,))
    return factored(live, edges, poly.difference(top))


def _declarations(root):
    """Read single-layer aliases directly when they name sums of disjoint pairs."""
    if root.impossible or root.excess:
        return None
    names = {}
    removed = 0
    for row in root.checks:
        z = max(row)
        if z.bit_count() != 1 or any(m.bit_count() != 2 for m in row-{z}):
            return None
        names[z] = row-{z}
        removed |= z
    products = []
    low = set()
    for m in root.phase:
        if not m & removed:
            low.symmetric_difference_update((m,))
        elif m & ~removed:
            return None
        elif m in names:
            low.symmetric_difference_update(names[m])
        else:
            a, b = bitlist(m)
            products.append((names[a], names[b]))
    if any(m & removed for p in names.values() for m in p):
        return None
    try:
        return factored(root.live ^ removed, products, low), root.d-len(names)
    except ValueError:
        return None


def decide(plan, d=0, *, sums=1 << 18):
    """Certify GAP before expansion when possible. No promise assumed."""
    if type(d) is not int or (sums is not None and (type(sums) is not int or sums < 0)):
        raise ValueError('expected integer exponent and a nonnegative sum budget')
    bound = min(F(1), F(2)**d*bias_bound(plan.rank))
    info = dict(rank=plan.rank, products=plan.rank//2, columns=plan.columns, d=d,
                interval=((1-bound)/2, (1+bound)/2), sums=0)
    if bound < F(1, 3):
        return dict(label='GAP', **info)
    if sums is not None and 1 << plan.rank > sums:
        return dict(label='UNRESOLVED', reason='quadratic sum cap', **info)
    sign = F(2)**(d-plan.live.bit_count())*plan.count()
    assert abs(sign) <= bound
    p = (1-sign)/2
    info.update(sums=1 << plan.rank, interval=(p, p), probability=p)
    label = 'NO' if p <= F(1, 3) else 'YES' if p >= F(2, 3) else 'GAP'
    return dict(label=label, **info)


def solve(circuit, output=0, *, variables=2048, sums=1 << 18):
    """Standalone pass. Fall back to explicit degree-four substitution if needed."""
    try:
        root = declare(forecast(circuit, output, variables=variables))
        direct = _declarations(root)
        if direct is not None:
            plan, d = direct
            return dict(route='declarations', **decide(plan, d, sums=sums))
        node = inline(root, Counter()) if root.checks else root
        if node is not None and not node.checks:
            plan = discover(node.live, node.phase)
            if plan is not None:
                return dict(route='coefficients', **decide(plan, node.d, sums=sums))
    except (Unsupported, RecursionError) as exc:
        return dict(label='UNRESOLVED', reason=str(exc))
    return dict(label='UNRESOLVED', reason='outside paired network pass')
