"""Discover local X/Z bases for monomial suffixes and reduce the measured bit."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from graphlib import TopologicalSorter
from heapq import heappop, heappush
from itertools import combinations

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from bqp_experiment_v5 import cone, normalize, substitute
from cancellation_geometry_v16 import quadratic_gap
from cancellation_geometry_v69 import Certificate
from reachable_readout import Cut, advance, decide as previous_decide, support_history
from transported_charge import compact_gates


def binary_model(n, clauses):
    """Literal 2*q+v says the endpoint basis bit on wire q equals v."""
    sources, targets = [], []
    for a, b in clauses:
        sources.extend((a ^ 1, b ^ 1))
        targets.extend((b, a))
    graph = coo_matrix(([True]*len(sources), (sources, targets)), shape=(2*n, 2*n)).tocsr()
    _, component = connected_components(graph, directed=True, connection='strong')
    if any(component[2*q] == component[2*q+1] for q in range(n)):
        return None
    order = TopologicalSorter()
    for c in component:
        order.add(int(c))
    for u, v in zip(sources, targets):
        if component[u] != component[v]:
            order.add(int(component[v]), int(component[u]))
    rank = {c: i for i, c in enumerate(order.static_order())}
    return sum(1 << q for q in range(n) if rank[component[2*q+1]] > rank[component[2*q]])


def longest_frame(gates, end, n, wire, axis):
    """Find the earliest start and a satisfying endpoint basis, with only the readout pinned."""
    unit = 2*wire + axis
    clauses = [(unit, unit)]
    lengths = [0]*(end+1)
    lengths[end] = 1
    toggled = 0
    for i in reversed(range(end)):
        name, *sites = gates[i]
        if name == 'H':
            toggled ^= 1 << sites[0]
        else:
            # If an axis is X in the active basis, this literal must be false.
            z_literals = [2*q + (((toggled >> q) & 1) ^ int(j == len(sites)-1))
                          for j, q in enumerate(sites)]
            clauses.extend(combinations(z_literals, 2))
        lengths[i] = len(clauses)
    lo, hi = 0, end
    while lo < hi:
        mid = (lo + hi)//2
        if binary_model(n, clauses[:lengths[mid]]) is None:
            lo = mid+1
        else:
            hi = mid
    model = binary_model(n, clauses[:lengths[lo]])
    assert model is not None
    return lo, model


def active_target(gate, frame):
    """Mask of X axes of the gate's reflection in this local basis."""
    sites = gate[1:]
    gate_mask = sum(1 << q for q in sites)
    return (frame ^ (1 << sites[-1])) & gate_mask


def framed_pull(poly, gate, frame):
    x = active_target(gate, frame)
    assert x.bit_count() <= 1
    if not x:
        return poly
    controls = sum(1 << q for q in gate[1:]) ^ x
    return substitute(poly, x, {x, controls})


@lru_cache(maxsize=8192)
def basis_rows(block, local_frame):
    """Rotate actual subspace columns before extracting their diagonal support."""
    for i, q in enumerate(block.wires):
        if local_frame >> i & 1:
            block = advance(block, ('H', q))
    return block.wires, block.support()


@lru_cache(maxsize=1024)
def chart(snapshot):
    return Cut(snapshot)


def basis_chart(blocks, frame):
    snapshot = []
    for block in blocks:
        local_frame = sum(((frame >> q) & 1) << i for i, q in enumerate(block.wires))
        snapshot.append(basis_rows(block, local_frame))
    return chart(tuple(snapshot))


def input_probability(poly, frame, bits):
    """Average a quadratic readout over the rotated product input, after pinning Z bits."""
    fixed_zero = ~(frame | bits)
    reduced = set()
    for monomial in poly:
        if not monomial & fixed_zero:
            reduced.symmetric_difference_update([monomial & frame])
    if any(m.bit_count() > 2 for m in reduced):
        return None
    gap = quadratic_gap(frozenset(reduced), frame)
    return (1-Fraction(gap, 1 << frame.bit_count()))/2


@dataclass(frozen=True)
class Edge:
    cut: int
    wire: int
    axis: int  # 0 measures Z; 1 measures X.
    flip: int


class Analysis:
    def __init__(self, circuit, output=0, initial=0, *, block_cap=4, degree=3):
        if block_cap < 1 or degree < 1:
            raise ValueError('positive block and degree bounds required')
        gates = normalize(circuit, output, initial)
        self.sites = sorted({output, *(q for g in gates for q in g[1:])})
        self.gates = compact_gates(gates, self.sites)
        self.out = self.sites.index(output)
        self.bits = sum(((initial >> q) & 1) << i for i, q in enumerate(self.sites))
        self.n = len(self.sites)
        self.history = support_history(self.gates, self.n, self.bits, block_cap, keep_spaces=True)
        self.degree = degree

    def scan(self, end, wire, axis):
        """Yield verified literal reductions or an exact probability in the discovered suffix."""
        start, frame = longest_frame(self.gates, end, self.n, wire, axis)
        raw = frozenset({1 << wire})
        reduced = None
        for i in range(end, start-1, -1):
            cut = basis_chart(self.history[i], frame)
            forms = set()
            if raw is not None:
                forms.add(cut.reduce(raw))
            if i == end:
                reduced = next(iter(forms))
            elif reduced is not None:
                reduced = cut.reduce(reduced)
                if any(m.bit_count() > self.degree for m in reduced):
                    reduced = None
            if reduced is not None:
                forms.add(reduced)
            for f in forms:
                if not f or f == {0}:
                    p = Fraction(int(0 in f))
                    yield Certificate('constant in discovered basis', p, p, cut=i)
                    return
                if i == 0:
                    p = input_probability(f, frame, self.bits)
                    if p is not None:
                        yield Certificate('quadratic on rotated input', p, p, cut=0)
                        return
                if i < end:
                    for q, flip in cut.literals(f, self.n):
                        yield Edge(i, q, (frame >> q) & 1, flip)
            if i == start or not forms:
                return
            gate = self.gates[i-1]
            if gate[0] == 'H':
                frame ^= 1 << gate[1]
            else:
                if raw is not None:
                    raw = framed_pull(raw, gate, frame)
                    if any(m.bit_count() > self.degree for m in raw):
                        raw = None
                if reduced is not None:
                    reduced = framed_pull(reduced, gate, frame)

    def decide(self, *, fallback=previous_decide):
        root = (len(self.gates), self.out, 0, 0)
        queue, seen = [root], {root}
        while queue:
            end, wire, axis, flip = heappop(queue)
            for item in self.scan(end, wire, axis):
                if isinstance(item, Certificate):
                    p = 1-item.lower if flip else item.lower
                    return Certificate(item.method, p, p, cut=item.cut)
                node = (item.cut, item.wire, item.axis, flip ^ item.flip)
                if node not in seen:
                    seen.add(node)
                    heappush(queue, node)
            if fallback is not None:
                # Preserve the previous entry point on the original input at the root.
                prefix = self.gates if (end,wire,axis,flip) == root else cone(self.gates[:end], wire)
                if axis:
                    prefix = prefix + [('H', wire)]
                cert = fallback(prefix, wire, self.bits)
                if cert.label != 'UNRESOLVED':
                    lo, hi = (1-cert.upper, 1-cert.lower) if flip else (cert.lower, cert.upper)
                    return Certificate('local basis / '+cert.method, lo, hi, cut=end)
        return Certificate('no decisive local-basis reduction', Fraction(0), Fraction(1))


def decide(circuit, output=0, initial=0, *, block_cap=4, degree=3):
    return Analysis(circuit, output, initial, block_cap=block_cap, degree=degree).decide()
