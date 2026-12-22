"""Sum path pairs using the shared coordinates, their differences, and quadratic Gauss sums."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import BudgetExceeded, binary_kernel, bitlist, phase_gates, toggle
from bqp_modular_experiment import elimination_order
from cancellation_geometry_v58 import eliminate
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v69 import Certificate
from joint_pattern import conjunction_cut


@dataclass
class Paths:
    phase: frozenset
    variables: int
    differences: int
    hadamards: int
    complement: bool
    impossible: bool
    internal_by_wire: dict


def compile_paths(circuit, output):
    gates, factors, flip = conjunction_cut(circuit, output)
    required = dict.fromkeys(factors, 1)
    while gates and gates[-1][0] == 'X':
        _, q = gates.pop()
        if q in required:
            required[q] ^= 1
    live = set(required)
    kept = []
    for gate in reversed(gates):
        if live.intersection(gate[1:]):
            kept.append(gate)
            live.update(gate[1:])
    stream = phase_gates(kept[::-1])
    last = {g[1]: i for i, g in enumerate(stream) if g[0] == 'H'}
    impossible = any(bit and q not in last for q, bit in required.items())
    wires, phase = {}, set()
    internal_by_wire = defaultdict(list)
    width = differences = hadamards = 0
    # A wire expression here is a path variable, None for zero, or mask 0 for one.
    for i, (name, *qs) in enumerate(stream):
        if name == 'H':
            q = qs[0]
            hadamards += 1
            before = wires.get(q)
            if i == last[q] and q in required:
                after = 0 if required[q] else None
            else:
                after = 1 << width
                width += 1
                if i != last[q]:
                    differences |= after
                    internal_by_wire[q].append(after)
            wires[q] = after
            factors_now = (before, after)
        else:
            factors_now = [wires.get(q) for q in qs]
        if None not in factors_now:
            mask = 0
            for v in factors_now:
                mask |= v
            toggle(phase, mask)
    return Paths(frozenset(phase), (1 << width)-1, differences, hadamards, flip, impossible, dict(internal_by_wire))


def _split(paths, equations=()):
    """Affine-feasible origin, Hessian-changing directions, and same-Hessian kernel."""
    constraints = defaultdict(int)
    for m in paths.phase:
        if m.bit_count() == 3:
            for b in bitlist(m):
                constraints[m ^ b] ^= b
    rows = list(constraints.values())
    equations = list(equations) + [(b, 0) for b in bitlist(paths.variables ^ paths.differences)]
    for u in binary_kernel(rows, paths.variables):
        diff = derivative(paths.phase, u)
        linear = sum(diff - {0})
        if linear:
            equations.append((linear, 0))
    solution = affine_space(equations, paths.variables.bit_count())
    if solution is None:
        return None
    origin, feasible, _ = solution
    pivots, changes, kernel = {}, [], []
    for v in feasible:
        image = sum(((v & row).bit_count() % 2) << i for i, row in enumerate(rows))
        move = v
        while image:
            pivot = image.bit_length()
            if pivot not in pivots:
                pivots[pivot] = image, move
                changes.append(move)
                break
            other, w = pivots[pivot]
            image ^= other
            move ^= w
        else:
            kernel.append(move)
    return origin, changes, kernel


def _span(basis):
    values = [0]
    for v in basis:
        values += [x ^ v for x in values]
    return values


def _sum_profiles(paths, origin, changes, kernel):
    width = paths.variables.bit_count()
    extra = []
    for j, r in enumerate(kernel):
        diff = derivative(paths.phase, r)
        extra.append((1 << (width+j), int(0 in diff), sum(diff - {0})))
    total = 0
    axes = (1 << (width+len(kernel)))-1
    for v in _span(changes):
        base = origin ^ v
        poly = set(derivative(paths.phase, base))
        for j, (bit, const, linear) in enumerate(extra):
            if (const + (linear & base).bit_count()) % 2:
                toggle(poly, bit)
            for x in bitlist(linear):
                toggle(poly, bit | x)
            for i in range(j):
                if (linear & kernel[i]).bit_count() % 2:
                    toggle(poly, bit | extra[i][0])
        total += quadratic_gap(frozenset(poly), axes)
    return Fraction(total, 1 << paths.hadamards)


def sector_mass(paths, equations, budget):
    """Signed contribution to the underlying (uncomplemented) event, or None on cap."""
    if type(budget) is not int or budget < 1:
        raise ValueError('positive integer branch budget required')
    equations = list(equations)
    if any(mask < 0 or mask & ~paths.differences or rhs not in (0, 1)
           for mask, rhs in equations):
        raise ValueError('each equation must be a parity of internal differences')
    split = _split(paths, equations)
    if split is None or paths.impossible:
        return Fraction(0)
    origin, changes, kernel = split
    if (1 << len(changes)) > budget:
        return None
    return _sum_profiles(paths, origin, changes, kernel)


def _paired(paths):
    # Independent second coordinates on internal edges; terminal coordinates are shared.
    rename = {v: 1 << j for j, v in enumerate(bitlist(paths.differences),
                                              paths.variables.bit_count())}
    poly = set(paths.phase)
    for m in paths.phase:
        toggle(poly, sum(rename.get(b, b) for b in bitlist(m)))
    return frozenset(poly), paths.variables | sum(rename.values())


def _cover(triples):
    remaining, greedy = list(triples), 0
    while remaining:
        counts = Counter(b for m in remaining for b in bitlist(m))
        best = max(counts, key=lambda b: (counts[b], -b))
        greedy |= best
        remaining = [m for m in remaining if not m & best]
    matched = 0
    for m in triples:
        if not matched & m:
            matched |= m
    return min((greedy, matched), key=int.bit_count)


def _sum_slices(poly, axes, cover, h):
    total = 0
    for assignment in _span(bitlist(cover)):
        fixed = set()
        zeros = cover ^ assignment
        for m in poly:
            if not m & zeros:
                toggle(fixed, m & ~cover)
        total += quadratic_gap(frozenset(fixed), axes ^ cover)
    return Fraction(total, 1 << h)


def _induced_matching(triples):
    used = 0
    selected = []
    for m in triples:
        if used & m:
            continue
        enlarged = used | m
        if any(t != m and t & m and t & enlarged == t for t in triples):
            continue
        used = enlarged
        selected.append(m)
    return selected


def bias_upper(count, exponent):
    """Upper-round 2^exponent (11/32)^(count/8) by exact eighth-power comparisons."""
    power = Fraction(2)**(8*exponent) * Fraction(11, 32)**count
    if power >= 1:
        return Fraction(1)
    scale, lo, hi = 4096, 0, 4096
    while hi-lo > 1:
        mid = (hi+lo)//2
        if mid**8 * power.denominator >= power.numerator * scale**8:
            hi = mid
        else:
            lo = mid
    return Fraction(hi, scale)


@dataclass
class Result:
    certificate: Certificate
    raw_differences: int
    profile_rank: int
    merged_dimensions: int
    mixed_pins: int
    induced_triples: int
    normalization_exponent: int
    table_width: int | None


def analyze(circuit, output, budget=None):
    if budget is None:
        budget = max(16, len(circuit))
    if type(budget) is not int or budget < 1:
        raise ValueError('positive integer branch budget required')
    paths = compile_paths(circuit, output)
    origin, changes, kernel = _split(paths)
    poly, axes = _paired(paths)
    triples = sorted(m for m in poly if m.bit_count() == 3)
    cover = _cover(triples)
    matched = _induced_matching(triples)
    exponent = axes.bit_count()-paths.hadamards
    table_width = None
    if paths.impossible:
        lo = hi = Fraction(0)
        method = 'unreachable path endpoint'
    elif (1 << min(len(changes), cover.bit_count())) <= budget:
        if len(changes) <= cover.bit_count():
            lo = hi = _sum_profiles(paths, origin, changes, kernel)
            method = 'merged path disagreements'
        else:
            lo = hi = _sum_slices(poly, axes, cover, paths.hadamards)
            method = 'mixed quadratic path slices'
    else:
        lo, hi = Fraction(0), bias_upper(len(matched), exponent)
        method = 'paired cubic bias bound'
        if hi >= Fraction(1, 8):
            try:
                order, table_width = elimination_order(poly, axes, max_width=budget.bit_length()-1)
            except BudgetExceeded:
                pass
            else:
                signed = eliminate(poly, axes, order, 1, None)['signed']
                lo = hi = Fraction(signed, 1 << paths.hadamards)
                method = 'local signed contraction of paired histories'
    if paths.complement:
        lo, hi = 1-hi, 1-lo
    return Result(Certificate(method, lo, hi), paths.differences.bit_count(), len(changes),
                  len(kernel), cover.bit_count(), len(matched), exponent, table_width)
