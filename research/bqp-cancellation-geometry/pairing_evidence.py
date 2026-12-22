"""One-sided promise evidence from joint guard disagreements and collision mass."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import bitlist, normalize
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate
from joint_pattern import conjunction_cut, mask_weights


@dataclass
class Collision:
    lower: Fraction
    upper: Fraction
    best_shift: int
    equality_upper: Fraction


def collision_bounds(guards, n, inverse_error=32):
    """Deterministic collision interval for a vector of cubic seed polynomials."""
    if type(inverse_error) is not int or inverse_error < 2:
        raise ValueError('inverse_error must be an integer >= 2')
    guards = tuple(frozenset(g) for g in guards)
    if n < 0:
        raise ValueError('negative seed count')
    for g in guards:
        check_phase(g, n, 3)
    signs, signs_den, signs_error = mask_weights(len(guards), inverse_error)
    phases = {}
    for mask, weight in signs:
        selected = set()
        for bit in bitlist(mask):
            selected.symmetric_difference_update(guards[bit.bit_length()-1])
        selected.discard(0)  # constants cancel in a difference
        phase = frozenset(selected)
        phases[phase] = phases.get(phase, 0) + weight

    shifts, shifts_den, shifts_error = mask_weights(n, inverse_error)
    live = (1 << n) - 1
    denominator = signs_den << n
    total = 0
    best, best_shift = denominator, 0
    for shift, weight in shifts:
        equality = 0
        for phase, multiplicity in phases.items():
            gap = quadratic_gap(derivative(phase, shift), live)
            equality += multiplicity * gap
        total += weight * equality
        if equality < best:
            best, best_shift = equality, shift
    upper = Fraction(total, denominator * shifts_den)
    leakage = 1 - (1 - signs_error) * (1 - shifts_error)
    lower = max(Fraction(0), (upper-leakage)/(1-leakage))
    return Collision(lower, upper, best_shift, Fraction(best, denominator))


def _certificate(upper, flip, method):
    if flip:
        return Certificate(method, 1-upper, Fraction(1))
    return Certificate(method, Fraction(0), upper)


def analyze(circuit, output, inverse_error=32):
    """Try private-seed pairing first and then all guards together via collisions."""
    if type(inverse_error) is not int or inverse_error < 2:
        raise ValueError('inverse_error must be an integer >= 2')
    gates, factors, flip = conjunction_cut(circuit, output)
    first_classical = next((i for i, gate in enumerate(gates) if gate[0] != 'H'), len(gates))
    seeds = [gate[1] for gate in gates[:first_classical]]
    if len(set(seeds)) != len(seeds) or any(g[0] == 'H' for g in gates[first_classical:]):
        raise Unsupported('requires distinct initial fair seeds and a reversible suffix')
    n = len(seeds)
    live = (1 << n) - 1
    upper = Fraction(1)
    guards = []
    for wire in factors:
        guard = predicate(seeds, gates[first_classical:], wire)
        guards.append(guard)
        for direction in bitlist(live):
            diff = derivative(guard, direction)
            if any(term.bit_count() > 2 for term in diff):
                continue
            gap = quadratic_gap(diff, live)
            # One endpoint fails for each disagreeing pair.
            failed = Fraction((1 << n) - gap, 4 << n)
            upper = min(upper, 1 - failed)
            if upper < Fraction(2, 3):
                return _certificate(upper, flip, 'single guard derivative')
    if any(term.bit_count() > 3 for guard in guards for term in guard):
        return _certificate(upper, flip, 'single guard derivatives')
    collision = collision_bounds(guards, n, inverse_error)
    # p^2 <= collision mass; tangent bound for sqrt at (2/3)^2.
    upper = min(upper, (1+collision.equality_upper)/2,
                Fraction(1, 3) + Fraction(3, 4)*collision.upper)
    return _certificate(upper, flip, 'joint guard disagreements and collision mass')


def spread_rejections(circuit, output):
    """Add two fair tags to separate rejection into four labels, retaining acceptance."""
    gates = normalize(circuit, output, 0)
    fresh = 1 + max([output] + [w for gate in gates for w in gate[1:]])
    u, v, a, b, partial, final = range(fresh, fresh+6)
    expanded = [('H', u), ('H', v)] + gates
    for tag, guard in ((u, a), (v, b)):
        expanded.extend([('X', guard), ('CX', tag, guard), ('CCX', output, tag, guard)])
    expanded.extend([('CCX', output, a, partial), ('CCX', partial, b, final)])
    return expanded, final, (output, a, b)
