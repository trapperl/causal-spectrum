"""Search for a minimum fixed set of arbitrary parities that removes degree three."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from random import Random

from bqp_experiment_v5 import bitlist, normalize, substitute
from function_compiler import Unsupported
from joint_compiler import combine, shared_parity, solve as previous
from predictive_compiler import forecast, quadratic_sum


def _insert(rows, x):
    if x < 0:
        raise ValueError('negative parity mask')
    while x:
        pivot = x & -x
        if pivot not in rows:
            rows[pivot] = x
            return True
        x ^= rows[pivot]
    return False


def basis(forms):
    """Increasing pivots. Later parities do not contain earlier pivots."""
    rows = {}
    for x in forms:
        _insert(rows, x)
    return tuple(rows[x] for x in sorted(rows))


def _span(forms):
    v = 0
    yield v
    for i in range(1, 1 << len(forms)):
        v ^= forms[(i & -i).bit_length()-1]
        yield v


def _restrict(triples, parity):
    pivot = parity & -parity
    p = substitute(triples, pivot, set(bitlist(parity ^ pivot)))
    return frozenset(m for m in p if m.bit_count() == 3)


def verifies(poly, forms):
    if any(m < 0 or m.bit_count() > 3 for m in poly):
        return False
    triples = frozenset(m for m in poly if m.bit_count() == 3)
    for parity in basis(forms):
        triples = _restrict(triples, parity)
    return not triples


def _tensor(triples):
    # rows[x] is the edge set of the contraction by the unit direction x.
    rows = {}
    for m in triples:
        for x in bitlist(m):
            rows.setdefault(x, set()).add(m ^ x)
    return rows


def _contraction(rows, v, cutoff):
    edges = set()
    for x in bitlist(v):
        edges.symmetric_difference_update(rows[x])
    adjacency = {}
    for edge in edges:
        a = edge & -edge
        b = edge ^ a
        adjacency[a] = adjacency.get(a, 0) ^ b
        adjacency[b] = adjacency.get(b, 0) ^ a
    out = {}
    for x in sorted(adjacency):
        _insert(out, adjacency[x])
        if len(out) > cutoff:
            return None
    return tuple(out[x] for x in sorted(out))


def _independent(rows, target):
    """Pick directions independent modulo the radical of the cubic form."""
    pivots = {}
    selected = []
    for x in sorted(rows):
        edges = rows[x].copy()
        while edges:
            top = min(edges)
            if top not in pivots:
                pivots[top] = edges
                selected.append(x)
                break
            edges ^= pivots[top]
        if len(selected) == target:
            break
    return selected


@dataclass(frozen=True)
class Search:
    status: str
    forms: tuple | None
    stats: dict

    @property
    def cases(self):
        return None if self.forms is None else 1 << len(self.forms)


class _Limit(Exception):
    pass


def find_parities(poly, depth, *, probes=50000):
    """Return minimum, absent through depth, or unknown on exhaustion.

    Variables and monomials use bit masks, with zero the constant one.
    Set probes=None for the complete parameterized search.
    """
    if type(depth) is not int or depth < 0:
        raise ValueError('nonnegative depth required')
    if probes is not None and (type(probes) is not int or probes < 0):
        raise ValueError('nonnegative probe limit or None required')
    if any(m < 0 or m.bit_count() > 3 for m in poly):
        raise ValueError('Boolean polynomial of degree at most three required')
    stats = Counter()
    triples = frozenset(m for m in poly if m.bit_count() == 3)

    def tick(field):
        if probes is not None and stats['probes'] >= probes:
            raise _Limit
        stats['probes'] += 1
        stats[field] += 1

    def visit(t, d):
        tick('visits')
        if not t:
            return ()
        if d == 0:
            return None
        if d == 1:
            parity = shared_parity(t)
            return (parity,) if parity else None
        rows = _tensor(t)
        # Every nonzero combination of the pivots has rank above 2d.
        # Try to express each new unit modulo those pivots at rank <= 2d.
        high, equations = [], {}
        for x in sorted(rows):
            for u in _span(high):
                tick('rank tests')
                if _contraction(rows, x | u, 2*d) is not None:
                    for a in bitlist(u):
                        equations[a] |= x
                    break
            else:
                high.append(x)
                equations[x] = x
                if len(high) > d:
                    stats['rank exclusions'] += 1
                    return None
        guess = tuple(equations.values())
        if verifies(t, guess):
            stats['rank recoveries'] += 1
            return guess

        # Try dense directions to certify exclusion. The seed affects cost
        # only. Every nonzero combination must pass the exact rank check.
        rng = Random(710)
        used = sum(rows)
        dense = []
        for _ in range(4*(d+1)):
            v = used & rng.getrandbits(used.bit_length())
            for u in _span(dense):
                tick('rank tests')
                if _contraction(rows, v ^ u, 2*d) is not None:
                    break
            else:
                dense.append(v)
                if len(dense) > d:
                    stats['dense exclusions'] += 1
                    return None

        # Low rank is necessary only. Search contractions on a small space.
        stats['general searches'] += 1
        directions = _independent(rows, d+1)
        if len(directions) <= d:
            # Fix a basis for all pair contractions. The common kernel is
            # the radical, so the restricted cubic part is zero.
            dual = {}
            for x, edges in rows.items():
                for edge in edges:
                    dual[edge] = dual.get(edge, 0) | x
            return basis(dual.values())
        seen = set()
        for v in _span(directions):
            if not v:
                continue
            tick('rank tests')
            out = _contraction(rows, v, 2*d)
            if out is None:
                continue
            assert out and len(out) % 2 == 0
            # At rank 2r, any r+1 independent rows span at least one
            # nonzero parity vanishing on the hypothesized solution space.
            for parity in _span(out[:len(out)//2+1]):
                if not parity or parity in seen:
                    continue
                seen.add(parity)
                rest = visit(_restrict(t, parity), d-1)
                if rest is not None:
                    return (parity, *rest)
        return None

    try:
        for d in range(depth+1):
            answer = visit(triples, d)
            if answer is not None:
                answer = basis(answer)
                assert len(answer) == d and verifies(triples, answer)
                return Search('minimum', answer, dict(stats))
    except (_Limit, RecursionError):
        return Search('unknown', None, dict(stats))
    return Search('absent', None, dict(stats))


def sliced_sum(live, poly, forms):
    """Exact signed count on all parity slices, polynomial storage per level."""
    forms = basis(forms)
    if (live < 0 or any(m & ~live for m in poly) or
            any(mask & ~live for mask in forms) or not verifies(poly, forms)):
        raise ValueError('invalid quadratic reduction')

    def evaluate(v, p, i):
        if i == len(forms):
            return quadratic_sum(v, p)
        x = forms[i] & -forms[i]
        rest = set(bitlist(forms[i] ^ x))
        return sum(evaluate(v ^ x, substitute(p, x, rest | c), i+1)
                   for c in (set(), {0}))
    return evaluate(live, poly, 0)


def solve(circuit, output=0, *, depth=4, probes=50000, variables=2048, budget=256):
    """Try simultaneous parity cuts, then retain the previous exact routes."""
    gates = normalize(circuit, output, 0)
    if type(budget) is not int or budget < 1:
        raise ValueError('positive integer budget required')
    search = None
    try:
        plan = forecast(gates, output, variables=variables)
    except Unsupported:
        plan = None
    if plan is not None and not plan.impossible:
        live, p = combine(plan)
        search = find_parities(p, min(depth, budget.bit_length()-1), probes=probes)
        if search.forms is not None:
            gap = sliced_sum(live, p, search.forms)
            sign = F(gap, 1 << (plan.hadamards+len(plan.checks)))
            prob = (1-sign)/2
            assert 0 <= prob <= 1
            label = 'YES' if prob >= F(2, 3) else 'NO' if prob <= F(1, 3) else 'GAP'
            return dict(label=label, probability=prob, method='parity set', search=search)
    result = previous(gates, output, variables=variables, budget=budget)
    result['search'] = search
    return result
