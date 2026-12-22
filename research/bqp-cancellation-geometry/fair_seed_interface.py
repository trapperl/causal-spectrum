"""Recognize exact or approximately uniform joint laws at a fair-seed cut."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import binary_kernel, bitlist, normalize
from cancellation_geometry_v9 import mul, value
from cancellation_geometry_v51 import basis
from cancellation_geometry_v69 import Certificate


def uniform_law(polys):
    """Return (origin, basis) if common input translations generate the affine hull."""
    coefficients = defaultdict(int)
    for j, poly in enumerate(polys):
        for term in poly:
            if term.bit_count() > 2:
                raise ValueError('expected quadratic coordinates')
            coefficients[term] |= 1 << j
    origin = coefficients.pop(0, 0)
    hull = basis(coefficients.values())
    nonlinear = 0
    for term in coefficients:
        if term.bit_count() == 2:
            nonlinear |= term
    # First try individual seeds occurring only linearly.
    easy = [column for m, column in coefficients.items() if not m & nonlinear]
    if len(basis(easy)) == len(hull):
        return origin, hull
    rows = []
    for poly in polys:
        polar = defaultdict(int)
        for term in poly:
            if term.bit_count() == 2:
                i, j = bitlist(term)
                polar[i] ^= j
                polar[j] ^= i
        rows.extend(polar.values())
    # The common radical splits as the easy coordinates plus this kernel.
    shifts = list(easy)
    for v in binary_kernel(rows, nonlinear):
        shifts.append(origin ^ sum(value(p, v) << j for j, p in enumerate(polys)))
    if len(basis(shifts)) == len(hull):
        return origin, hull
    return None


def private_rank_bound(polys, radius):
    """Bound total variation from uniform using disjoint principal polar submatrices."""
    radius = Fraction(radius)
    owners = {}
    for j, poly in enumerate(polys):
        for term in poly:
            if term.bit_count() == 2:
                for b in bitlist(term):
                    if owners.setdefault(b, j) != j:
                        owners[b] = -1
    bound = Fraction(1)
    for j, poly in enumerate(polys):
        rows = defaultdict(int)
        for term in poly:
            if term.bit_count() == 2:
                a, b = bitlist(term)
                if owners[a] == owners[b] == j:
                    rows[a] ^= b
                    rows[b] ^= a
        rank = len(basis(rows.values()))
        bound *= 1 + Fraction(1, 1 << rank)
        if bound > 1 + 4*radius**2:
            return False
    return True


@dataclass
class Interface:
    gates: list
    fair_wires: list
    cut: int
    error: Fraction

    def bounds(self, lower, upper):
        method = 'uniform affine interface' if not self.error else 'private quadratic rank at interface'
        return Certificate(method, max(Fraction(0), lower-self.error),
                           min(Fraction(1), upper+self.error), self.cut)

    def enumerate(self, output, budget):
        count = 1 << len(self.fair_wires)
        if count > budget:
            return None
        suffix = self.gates[len(self.fair_wires):]
        accepted = 0
        for mask in range(count):
            ones = {self.fair_wires[b.bit_length()-1] for b in bitlist(mask)}
            for gate in suffix:
                if all(q in ones for q in gate[1:-1]):
                    ones.symmetric_difference_update((gate[-1],))
            accepted += output in ones
        p = Fraction(accepted, count)
        return self.bounds(p, p)


def reduce_interface(circuit, output, radius=Fraction(1, 16)):
    radius = Fraction(radius)
    if not 0 <= radius < Fraction(1, 6):
        raise ValueError('require 0 <= radius < 1/6')
    gates = normalize(circuit, output, 0)
    seeds = {}
    cut = 0
    while cut < len(gates) and gates[cut][0] == 'H':
        q = gates[cut][1]
        if q in seeds:
            return None
        seeds[q] = len(seeds)
        cut += 1
    if not seeds:
        return None
    start = cut
    for i in range(start, len(gates)):
        gate = gates[i]
        if gate[0] == 'H':
            return None
        if any(q in seeds for q in gate[1:]):
            cut = i+1
    if cut == start:
        return None
    live = {output} | {q for gate in gates[cut:] for q in gate[1:]}
    state = {q:frozenset({1 << index}) for q, index in seeds.items()}
    zero = frozenset()
    for gate in gates[start:cut]:
        name, *qs = gate
        if name == 'X':
            change = {0}
        elif name == 'CX':
            change = state.get(qs[0], zero)
        else:
            change = mul(state.get(qs[0], zero), state.get(qs[1], zero))
        poly = state.get(qs[-1], zero) ^ change
        if any(m.bit_count() > 2 for m in poly):
            return None
        state[qs[-1]] = poly
    wires = sorted(q for q in live if state.get(q))
    law = uniform_law([state[q] for q in wires])
    error = Fraction(0)
    if law is None:
        varying = [q for q in wires if state[q] != {0}]
        if (not radius or len(varying) >= len(seeds)
                or not private_rank_bound([state[q] for q in varying], radius)):
            return None
        varying_set = set(varying)
        origin = sum(1 << i for i, q in enumerate(wires) if q not in varying_set)
        directions = [1 << i for i, q in enumerate(wires) if q in varying_set]
        error = radius
    else:
        origin, directions = law
    if len(directions) >= len(seeds):
        return None
    if len(directions) == len(wires):
        fair = wires
        prefix = [('H', q) for q in fair]
    else:
        first = max(live | set(state))+1
        fair = list(range(first, first+len(directions)))
        prefix = [('H', q) for q in fair]
        prefix.extend(('X', wires[b.bit_length()-1]) for b in bitlist(origin))
        for q, direction in zip(fair, directions):
            prefix.extend(('CX', q, wires[b.bit_length()-1]) for b in bitlist(direction))
    return Interface(prefix + gates[cut:], fair, cut, error)
