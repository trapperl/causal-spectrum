"""Bound a two-phase decision by cancelling aligned Fourier branches."""
from collections import defaultdict
from fractions import Fraction

from bqp_experiment_v5 import binary_kernel, bitlist
from cancellation_geometry_v9 import mul
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v17 import span
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v60 import readout_branches
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate


def alignment(left, right, n):
    """Find t,l such that right(x) = left(x+t) + l.x + a constant."""
    difference = left ^ right
    if any(m.bit_count() > 2 for m in difference):
        return None
    rows = defaultdict(int)
    for term in left:
        if term.bit_count() == 3:
            for bit in bitlist(term):
                rows[term ^ bit] ^= bit
    quadratics = {m for m in difference if m.bit_count() == 2}
    equations = [(rows.get(m, 0), int(m in quadratics)) for m in rows.keys() | quadratics]
    solution = affine_space(equations, n)
    if solution is None:
        return None
    t = solution[0]
    linear = difference ^ derivative(left, t)
    assert all(m.bit_count() <= 1 for m in linear)
    return t, sum(linear)


def hull_mass(bad, phase, n):
    """Mass of the affine hull of bad=1 under the squared Walsh spectrum of phase."""
    if not bad:
        return Fraction(0)
    # Columns are coefficients of the unknown affine equation (v.w + c).
    # Multiplication uses the Boolean relation w_i squared equals w_i.
    rows = defaultdict(int)
    for monomial in bad:
        rows[monomial] ^= 1 << n
        for i in range(n):
            bit = 1 << i
            rows[monomial | bit] ^= bit
    variables = (1 << n)-1
    equations = tuple(binary_kernel(rows.values(), (1 << (n+1))-1))
    assert len(equations) <= max(m.bit_count() for m in bad)
    total = 0
    for equation in span(equations):
        mask = equation & variables
        bias = quadratic_gap(derivative(phase, mask), variables)
        total += -bias if equation >> n else bias
    return Fraction(total, 1 << (n + len(equations)))


def solve_phases(first, second, n, shift, offset=False):
    if n < 1 or not 0 <= shift < 1 << n:
        raise ValueError('invalid data width or readout mask')
    check_phase(first, n, 3)
    check_phase(second, n, 4)
    if not shift:
        return Certificate('constant parity', Fraction(int(offset)), Fraction(int(offset)))
    weight, (left, right) = readout_branches(first, second, n, shift)
    found = alignment(left, right, n-1)
    if found is None:
        return Certificate('no translation alignment', Fraction(0), Fraction(1))
    _, frequency_shift = found
    changed = derivative(weight, frequency_shift)
    positive = mul(weight, changed)
    negative = positive ^ changed
    upper = (1 + hull_mass(positive, left, n-1))/2
    lower = (1 - hull_mass(negative, left, n-1))/2
    if offset:
        lower, upper = 1-upper, 1-lower
    return Certificate('aligned disagreement hulls', lower, upper)


def solve(circuit, output):
    best = None
    for data, prefix, marker, middle, marker2, shift, offset in phase_blocks(circuit, output):
        try:
            n = len(data)
            first = predicate(data, prefix[n:], marker)
            second = predicate(data, middle, marker2)
            mask = sum(1 << i for i, wire in enumerate(data) if wire in shift)
            result = solve_phases(first, second, n, mask, offset)
            if best is None:
                best = result
            else:
                best = Certificate('combined layout bounds', max(best.lower, result.lower),
                                   min(best.upper, result.upper))
            if best.label != 'UNRESOLVED':
                return best
        except Unsupported:
            continue
    if best is not None:
        return best
    raise Unsupported('requires a verified two-phase layout and recoverable predicates')
