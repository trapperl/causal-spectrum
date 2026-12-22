"""Keep well-connected wires visible before summing private path variables."""
from fractions import Fraction
from functools import reduce
from math import prod
from operator import or_

from bqp_experiment_v5 import bitlist, signed_components
from cancellation_geometry_v8 import subassignments
from cancellation_geometry_v9 import value
from cancellation_geometry_v16 import quadratic_gap
from cancellation_geometry_v69 import Certificate
from residual_summaries import restricted


def degree_cuts(paths):
    wires = paths.internal_by_wire
    owner = {b:q for q,bits in wires.items() for b in bits}
    neighbors = {q:set() for q in wires}
    for term in paths.phase:
        touched = {owner[b] for b in bitlist(term)}
        for q in touched:
            neighbors[q].update(touched - {q})
    by_degree = {}
    for q, adj in neighbors.items():
        degree = len(adj)
        by_degree[degree] = by_degree.get(degree, 0) | sum(wires[q])
    visible = paths.variables
    yield visible
    for degree in sorted(by_degree):
        visible ^= by_degree[degree]
        yield visible


def components(scopes, bits):
    # Include isolated binary variables, which still contribute to the sum.
    return signed_components(set(scopes).union(bitlist(bits)), bits)


def local_tables(phase, private, budget):
    blocks = components((m & private for m in phase), private)
    terms = {b:set() for b in blocks}
    owner = {x:b for b in blocks for x in bitlist(b)}
    for m in phase:
        inside = m & private
        if inside:
            terms[owner[inside & -inside]].add(m)
    tables = []
    for block, local in terms.items():
        boundary = reduce(or_, local, 0) & ~private
        quadratic = all((m & private).bit_count() <= 2 for m in local)
        work_bits = boundary if quadratic else boundary | block
        if 1 << work_bits.bit_count() > budget:
            return None
        weights = {}
        for y in subassignments(boundary):
            p = restricted(local, boundary, y)
            if quadratic:
                weights[y] = quadratic_gap(frozenset(p), block)
            else:
                weights[y] = sum(1-2*value(p,x) for x in subassignments(block))
        tables.append((boundary, weights))
    return tables


def remaining_sum(visible, phase, tables, budget, absolute):
    scopes = [mask for mask,_ in tables]
    if not absolute:
        scopes.extend(phase)
    blocks = components(scopes, visible)
    if any(1 << block.bit_count() > budget for block in blocks):
        return None
    total = prod(row[0] for mask,row in tables if not mask)
    if absolute:
        total = abs(total)
    elif 0 in phase:
        total = -total
    for block in blocks:
        factors = [(mask,row) for mask,row in tables if mask & block]
        signs = {m for m in phase if m & block} if not absolute else set()
        subtotal = 0
        for y in subassignments(block):
            weight = prod(row[y & mask] for mask,row in factors)
            subtotal += abs(weight) if absolute else (1-2*value(signs,y))*weight
        total *= subtotal
    return total


def certificate(paths, budget):
    if paths.variables != paths.differences or paths.impossible:
        return None
    for visible in degree_cuts(paths):
        private = paths.variables ^ visible
        tables = local_tables(paths.phase, private, budget)
        if tables is None:
            continue
        visible_phase = {m for m in paths.phase if not m & private}
        for absolute in (False, True):
            numerator = remaining_sum(visible, visible_phase, tables, budget, absolute)
            if numerator is None:
                continue
            hi = min(Fraction(1), Fraction(numerator**2, 1 << paths.hadamards))
            lo = Fraction(0) if absolute else hi
            if paths.complement:
                lo,hi = 1-hi,1-lo
            method = 'visible-wire absolute sum' if absolute else 'exact visible-wire sum'
            result = Certificate(method, lo, hi)
            if result.label != 'UNRESOLVED':
                return result
    return None
