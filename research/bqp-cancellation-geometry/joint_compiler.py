"""Combine quadratic checks and interference into a single cubic sign.

Plans are built before evaluating any quadratic sums. A separate bounded
search gives a guarantee for small covers by individual coordinates.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F

from bqp_experiment_v5 import (bitlist, coordinate_reduce, normalize,
                               signed_components, substitute)
from function_compiler import Unsupported
from predictive_compiler import forecast, quadratic_sum, solve as previous


def combine(plan):
    """Use a fresh binary multiplier for each remaining check."""
    live = plan.live
    phase = set(plan.phase)
    for check in plan.checks:
        t = 1 << live.bit_length()
        live |= t
        phase.update(t | m for m in check)
    return live, frozenset(phase)


def _triples(p):
    return [m for m in p if m.bit_count() == 3]


def shared_parity(triples):
    """Find an arbitrary linear parity whose two slices are quadratic.

    On a nonempty cubic part a single witness triple leaves only seven
    candidates. Test each by exact Boolean substitution on the cubic part.
    """
    if not triples:
        return 0
    witness = min(triples)
    bits = tuple(bitlist(witness))
    extensions = {b: 0 for b in bits}
    for term in triples:
        missing = witness & ~term
        if missing.bit_count() == 1:
            extensions[missing] ^= term & ~witness
    candidates = []
    for label in range(1, 8):
        mask = 0
        for j, b in enumerate(bits):
            if label >> j & 1:
                mask ^= b | extensions[b]
        candidates.append(mask)
    for mask in sorted(candidates, key=lambda m: (m.bit_count(), m)):
        x = mask & -mask
        low = substitute(triples, x, set(bitlist(mask ^ x)))
        if not _triples(low):
            return mask
    return 0


def _cover(triples, depth, stats):
    """Complete through the specified number of individual coordinate cuts."""
    stats['cover probes'] += 1
    if not triples:
        return 0
    if depth == 0:
        return None
    freq = Counter(x for m in triples for x in bitlist(m))
    for x in sorted(bitlist(min(triples)), key=lambda u: -freq[u]):
        rest = _cover([m for m in triples if not m & x], depth-1, stats)
        if rest is not None:
            return x | rest
    return None


@dataclass(frozen=True)
class Node:
    kind: str
    scale: int = 1
    live: int = 0
    poly: frozenset = frozenset()
    children: tuple = ()

    @property
    def price(self):
        return int(self.kind == 'quadratic') + sum(c.price for c in self.children)

    def value(self):
        if self.kind == 'constant':
            return self.scale
        if self.kind == 'quadratic':
            return self.scale * quadratic_sum(self.live, self.poly)
        if self.kind == 'sum':
            return self.scale * sum(c.value() for c in self.children)
        assert self.kind == 'product'
        value = self.scale
        for c in self.children:
            value *= c.value()
        return value


def _slices(live, p, parity):
    pivot = parity & -parity
    others = set(bitlist(parity ^ pivot))
    for value in (0, 1):
        replacement = others | ({0} if value else set())
        yield live ^ pivot, substitute(p, pivot, replacement)


def _axis_pair(p, choices, degree):
    """Sum a bit appearing only in linear or quadratic terms."""
    x = min(bitlist(choices), key=lambda b: (degree[b], b))
    derivative = {m ^ x for m in p if m & x}
    rest = frozenset(m for m in p if not m & x)
    if derivative == {0}:
        return 0, frozenset(), 0
    y = min(derivative-{0}, key=lambda b: (degree[b], b))
    return 2, substitute(rest, y, derivative-{y}), x | y


def _adaptive(live, p, stats, cap):
    stats['calls'] += 1
    if stats['calls'] > cap:
        raise Unsupported('joint discovery cap')
    scale = 1
    while True:
        if 0 in p:
            p = p-{0}
            scale = -scale
        used = 0
        for m in p:
            used |= m
        scale <<= (live ^ used).bit_count()
        live = used
        if not p:
            return Node('constant', scale)
        triples = _triples(p)
        if not triples:
            return Node('quadratic', scale, live, p)
        cubic = 0
        for m in triples:
            cubic |= m
        if live ^ cubic:
            degree = Counter(x for m in p for x in bitlist(m))
            factor, p, removed = _axis_pair(p, live ^ cubic, degree)
            stats['axis pairs'] += 1
            if not factor:
                return Node('constant', 0)
            live ^= removed
            scale *= factor
            continue
        parts = signed_components(p, live)
        if len(parts) > 1:
            stats['products'] += 1
            children = []
            for part in sorted(parts):
                child = _adaptive(part, frozenset(m for m in p if m & part), stats, cap)
                if not child.scale:
                    return Node('constant', 0)
                children.append(child)
            return Node('product', scale, children=tuple(children))
        cut = shared_parity(triples)
        if cut:
            stats['parity' if cut.bit_count() > 1 else 'single bit'] += 1
            break
        # Reuse the project's affine-derivative pairing, now on the joint
        # phase including both data bits and check multipliers.
        step = coordinate_reduce(p, live)
        if step is None:
            degree = Counter(x for m in triples for x in bitlist(m))
            cut = max(degree, key=lambda x: (degree[x], -x))
            stats['branches'] += 1
            break
        factor, p, live = step
        stats['pairings'] += 1
        if not factor:
            return Node('constant', 0)
        scale *= factor
    children = tuple(_adaptive(u, q, stats, cap) for u, q in _slices(live, p, cut))
    return Node('sum', scale, children=children)


def _static(live, p, mask):
    if not mask:
        assert not _triples(p)
        return Node('quadratic', 1, live, p)
    bit = mask & -mask
    return Node('sum', children=tuple(_static(u, q, mask ^ bit)
                                      for u, q in _slices(live, p, bit)))


@dataclass(frozen=True)
class JointPlan:
    source: object
    root: Node | None
    route: str
    stats: dict

    @property
    def evaluations(self):
        return self.root.price if self.root is not None else self.source.evaluations

    def sign(self):
        if self.root is None:
            return self.source.sign(self.evaluations)
        return F(self.root.value(), 1 << (self.source.hadamards+len(self.source.checks)))


def compile_plan(plan, budget=256, calls=None):
    """Prefer the cheaper of the joint tree and direct quadratic selections."""
    if type(budget) is not int or budget < 1:
        raise ValueError('positive integer budget required')
    if plan.evaluations <= 1:
        return JointPlan(plan, None, 'direct', {})
    live, poly = combine(plan)
    stats = Counter()
    try:
        root = _adaptive(live, poly, stats, 8*budget if calls is None else calls)
        if root.price <= budget and root.price < plan.evaluations:
            return JointPlan(plan, root, 'joint', dict(stats))
    except (Unsupported, RecursionError):
        stats['adaptive stopped'] += 1
    if plan.evaluations <= budget:
        return JointPlan(plan, None, 'direct', dict(stats))
    mask = _cover(_triples(poly), budget.bit_length()-1, stats)
    if mask is None:
        raise Unsupported('joint evaluation cap')
    return JointPlan(plan, _static(live, poly, mask), 'cover', dict(stats))


def solve(circuit, output=0, *, budget=256, calls=None, variables=2048, nodes=100000):
    gates = normalize(circuit, output, 0)
    try:
        source = forecast(gates, output, variables=variables)
        plan = compile_plan(source, budget, calls)
    except Unsupported:
        return previous(gates, output, nodes=nodes, budget=budget, variables=variables)
    p = (1-plan.sign())/2
    assert 0 <= p <= 1
    label = 'YES' if p >= F(2, 3) else 'NO' if p <= F(1, 3) else 'GAP'
    return dict(label=label, probability=p, method=plan.route, plan=plan)
