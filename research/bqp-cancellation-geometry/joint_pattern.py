"""Certify one joint pattern by averaging polynomially many parity moments."""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import reduce
from operator import or_
from dataclasses import dataclass

from bqp_experiment_v5 import binary_kernel, bitlist, normalize, parity, signed_components
from cancellation_geometry_v9 import mul, value
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v51 import apply, basis
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate
from complementary_chain import irreducible, small_bias_point
from shared_guard_forms import polar


def _field_bits(width, inverse_error):
    needed = max(2, (width - 1) * inverse_error)
    return (needed - 1).bit_length()


def _mask_count(width, inverse_error):
    return 1 << min(width, 2 * _field_bits(width, inverse_error))


def mask_weights(width, inverse_error):
    """Exact or finite-field masks, multiplicities, denominator and leakage."""
    bits = _field_bits(width, inverse_error)
    if width <= 2 * bits:
        weights = ((s, 1) for s in range(1 << width))
        denominator = 1 << width
        leakage = Fraction(0)
    else:
        field = 1 << bits
        modulus = irreducible(bits)
        counts = Counter(small_bias_point(x, y, width, modulus)
                         for x in range(field) for y in range(field))
        weights = counts.items()
        denominator = field * field
        leakage = Fraction(width - 1, field)
    return weights, denominator, leakage


def pattern_interval(width, target, moment, inverse_error=8):
    """moment(s) is the exact sign mean of parity s on the same distribution."""
    if (not isinstance(width, int) or width < 0 or not isinstance(target, int)
            or not 0 <= target < 1 << width):
        raise ValueError('pattern must fit its nonnegative width')
    if not isinstance(inverse_error, int) or inverse_error < 2:
        raise ValueError('inverse_error must be an integer of at least two')
    weights, denominator, leakage = mask_weights(width, inverse_error)
    total = 0
    for s, count in weights:
        sign = -1 if (target & s).bit_count() % 2 else 1
        total += count * sign * (moment(s) if s else 1)
    upper = Fraction(total, denominator)
    lower = max(Fraction(0), (upper - leakage) / (1 - leakage))
    return Certificate('joint pattern from parity moments', lower, upper)


def walsh_pattern(phase, n, forms, target, inverse_error=8):
    """One affine pattern of the squared Walsh distribution of a cubic phase."""
    check_phase(phase, n, 3)
    forms = tuple(forms)
    if any(v < 0 or v.bit_length() > n for v in forms):
        raise ValueError('parity outside the register')
    live = (1 << n) - 1

    def moment(s):
        direction = apply(forms, s)
        return Fraction(quadratic_gap(derivative(phase, direction), live), 1 << n)

    return pattern_interval(len(forms), target, moment, inverse_error)


@dataclass
class Compiled:
    variables: int
    named_controls: int
    polynomials: tuple
    target: int
    flip: bool


def conjunction_cut(circuit, output):
    """Return the prefix, required wire factors and output complement on zero input."""
    gates = normalize(circuit, output, 0)
    flip = bool(gates and gates[-1] == ('X', output))
    if flip:
        gates.pop()
    first_write = {}
    for index, gate in enumerate(gates):
        first_write.setdefault(gate[-1], index)

    # A first write into a zero target is its controls' product. Repeated
    # factors represent the same Boolean value and can be kept just once.
    factors = {output}
    cut = len(gates)
    while cut:
        gate = gates[cut - 1]
        if gate[0] != 'CCX' or first_write[gate[-1]] != cut - 1:
            break
        cut -= 1
        if gate[-1] in factors:
            factors.remove(gate[-1])
            factors.update(gate[1:3])
    return gates[:cut], sorted(factors), flip


def compile_joint(circuit, output):
    """Read fair-coin gates. Name nonlinear controls only when degree would exceed two."""
    gates, factors, flip = conjunction_cut(circuit, output)
    state = {}
    equalities = []
    n = 0
    classical = False
    for name, *wires in gates:
        target = wires[-1]
        if name == 'H':
            if classical or target in state:
                raise Unsupported('expected independent initial fair bits')
            state[target] = frozenset({1 << n})
            n += 1
            continue
        classical = True
        if name == 'X':
            update = {0}
        elif name == 'CX':
            update = state.get(wires[0], frozenset())
        else:
            controls = [state.get(w, frozenset()) for w in wires[:2]]
            update = mul(*controls)
            if any(term.bit_count() > 2 for term in update):
                for i, control in enumerate(controls):
                    if any(term.bit_count() == 2 for term in control):
                        name_bit = frozenset({1 << n})
                        n += 1
                        equalities.append(name_bit ^ control)
                        controls[i] = name_bit
                update = mul(*controls)
        state[target] = state.get(target, frozenset()) ^ update

    guards = tuple(state.get(w, frozenset()) for w in factors)
    polynomials = guards + tuple(equalities)
    return Compiled(n, len(equalities), polynomials, (1 << len(guards)) - 1, flip)


@dataclass
class ReducedPattern:
    polynomials: tuple
    target: int
    layers: tuple
    sources: tuple
    impossible: bool = False


def _independent_checks(polynomials, target, sources):
    """Reduce Boolean equations as GF(2) linear equations on their monomials."""
    pivots = {}
    for i, poly in enumerate(polynomials):
        terms = set(poly)
        source = sources[i]
        rhs = ((target >> i) & 1) ^ (0 in terms)
        terms.discard(0)
        while terms:
            pivot = max(terms)
            if pivot not in pivots:
                pivots[pivot] = (frozenset(terms), rhs, source)
                break
            row, bit, combination = pivots[pivot]
            terms.symmetric_difference_update(row)
            rhs ^= bit
            source ^= combination
        else:
            if rhs:
                return None
    equations = tuple(pivots.values())
    return (tuple(row for row, _, _ in equations),
            sum(bit << i for i, (_, bit, _) in enumerate(equations)),
            tuple(source for _, _, source in equations))


def reduce_pattern(polynomials, target, variables):
    """Integrate constant translations of the required quadratic checks until closure."""
    polynomials = tuple(frozenset(poly) for poly in polynomials)
    if variables < 0 or not 0 <= target < 1 << len(polynomials):
        raise ValueError('invalid variable count or target pattern')
    for poly in polynomials:
        check_phase(poly, variables, 2)
    active = (1 << variables) - 1
    layers = []
    sources = tuple(1 << i for i in range(len(polynomials)))
    while True:
        system = _independent_checks(polynomials, target, sources)
        if system is None:
            return ReducedPattern((), 0, tuple(layers), (), impossible=True)
        polynomials, target, sources = system
        if not polynomials:
            return ReducedPattern((), 0, tuple(layers), ())
        rows = (row for poly in polynomials for row in polar(poly, active))
        directions = binary_kernel(rows, active)
        # Constants were moved to the right-hand side. On this kernel
        # F(u+d) XOR F(u) equals F(d) for every u.
        shifts = basis(sum(value(poly, d) << i for i, poly in enumerate(polynomials))
                       for d in directions)
        if not shifts:
            return ReducedPattern(polynomials, target, tuple(layers), sources)
        layers.append(len(shifts))
        keep = binary_kernel(shifts, (1 << len(polynomials)) - 1)
        projected = []
        new_sources = []
        new_target = 0
        for i, mask in enumerate(keep):
            poly = set()
            for bit in bitlist(mask):
                poly.symmetric_difference_update(polynomials[bit.bit_length() - 1])
            projected.append(frozenset(poly))
            new_target |= parity(mask & target) << i
            new_sources.append(apply(sources, mask))
        polynomials, target, sources = projected, new_target, new_sources


@dataclass
class LocalMoment:
    variables: int
    equations: list
    guards: dict

    def mean(self, mask):
        phase = set()
        for index, terms in self.guards.items():
            if mask >> index & 1:
                phase.symmetric_difference_update(terms)
        if not phase:
            return 1  # Exactly one consistent set of names per assignment of local seeds.
        total = 0
        for choice in range(1 << len(self.equations)):
            combined = phase.copy()
            for bit in bitlist(choice):
                combined.symmetric_difference_update(self.equations[bit.bit_length() - 1])
            total += quadratic_gap(combined, self.variables)
        return Fraction(total, 1 << self.variables.bit_count())


@dataclass
class FactoredMoments:
    width: int
    constants: int
    parts: tuple

    def mean(self, mask):
        result = -1 if parity(mask & self.constants) else 1
        for part in self.parts:
            result *= part.mean(mask)
            if not result:
                break
        return result


def factor_moments(compiled):
    """Group inputs needed by parity contributions, keeping each name definition intact."""
    width = len(compiled.polynomials) - compiled.named_controls
    guards = compiled.polynomials[:width]
    equations = compiled.polynomials[width:]
    supports = [reduce(or_, eq, 0) for eq in equations]
    edges = set(supports)
    for guard in guards:
        edges.update(guard)
    owners = {}
    parts = []
    for variables in sorted(signed_components(edges, (1 << compiled.variables) - 1)):
        part = LocalMoment(variables, [], defaultdict(set))
        parts.append(part)
        for bit in bitlist(variables):
            owners[bit] = part
    for eq, support in zip(equations, supports):
        owners[support & -support].equations.append(eq)
    constants = 0
    for index, guard in enumerate(guards):
        for term in guard:
            if term:
                owners[term & -term].guards[index].add(term)
            else:
                constants |= 1 << index
    return FactoredMoments(width, constants, tuple(part for part in parts if part.guards))


def solve(circuit, output, inverse_error=8):
    """Choose between a global translation quotient and independent local parity means."""
    if type(inverse_error) is not int or inverse_error < 2:
        raise ValueError('inverse_error must be an integer of at least two')
    compiled = compile_joint(circuit, output)
    n = compiled.variables
    reduced = reduce_pattern(compiled.polynomials, compiled.target, n)
    if reduced.impossible:
        p = Fraction(int(compiled.flip))
        return Certificate('inconsistent joint pattern', p, p)
    polynomials = reduced.polynomials
    live = (1 << n) - 1

    def moment(s):
        combined = set()
        for bit in bitlist(s):
            combined.symmetric_difference_update(polynomials[bit.bit_length() - 1])
        return Fraction(quadratic_gap(combined, live), 1 << n)

    exponent = compiled.named_controls - sum(reduced.layers)
    scale = Fraction(2) ** exponent
    precision = inverse_error << max(0, exponent)
    method = 'joint pattern after uniform translations'
    interval = None
    if exponent > 0:
        factors = factor_moments(compiled)
        local_cost = sum(1 << len(part.equations) for part in factors.parts)
        target = compiled.target & ((1 << factors.width) - 1)
        if _mask_count(factors.width, inverse_error) * local_cost < _mask_count(len(polynomials), precision):
            interval = pattern_interval(factors.width, target, factors.mean, inverse_error)
            scale = 1
            method = 'joint pattern from independent parity contributions'
    if interval is None:
        interval = pattern_interval(len(polynomials), reduced.target, moment, precision)
    lower = max(Fraction(0), scale * interval.lower)
    upper = min(Fraction(1), scale * interval.upper)
    if compiled.flip:
        lower, upper = 1 - upper, 1 - lower
    return Certificate(method, lower, upper)
