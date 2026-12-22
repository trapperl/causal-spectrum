"""Price a quadratic gate history on disjoint, physically weighted affine spaces."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import bitlist
from cancellation_geometry_v8 import subassignments
from cancellation_geometry_v16 import quadratic_gap
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v69 import Certificate
from joint_pattern import Compiled, compile_joint, factor_moments, pattern_interval, reduce_pattern
from quadratic_sector import pull


@dataclass
class Plan:
    seeds: int
    equations: tuple
    guards: tuple
    target: int
    cover: int


def make_plan(compiled):
    seeds = compiled.variables - compiled.named_controls
    width = len(compiled.polynomials) - compiled.named_controls
    replacements = {}
    basis = {}
    equations = []
    for index, definition in enumerate(compiled.polynomials[width:]):
        old_bit = 1 << (seeds + index)
        expression = pull(definition ^ {old_bit}, replacements)
        quad = {term for term in expression if term.bit_count() == 2}
        affine = expression - quad
        while quad:
            pivot = max(quad)
            if pivot not in basis:
                break
            row, equivalent = basis[pivot]
            quad ^= row
            affine ^= equivalent
        if quad:
            fresh = 1 << (seeds + len(equations))
            equivalent = affine ^ {fresh}
            equations.append(quad | equivalent)
            basis[max(quad)] = (quad, equivalent)
            replacements[old_bit] = {fresh}
        else:
            replacements[old_bit] = affine

    edges = {term for eq in equations for term in eq if term.bit_count() == 2}
    cover = 0
    for edge in sorted(edges):
        if not edge & cover:
            cover |= edge
    guards = tuple(pull(poly, replacements) for poly in compiled.polynomials[:width])
    return Plan(seeds, tuple(equations), guards, compiled.target & ((1 << width)-1), cover)


def affine_branches(plan):
    n = plan.seeds + len(plan.equations)
    for ones in subassignments(plan.cover):
        pins = {bit: ({0} if bit & ones else set()) for bit in bitlist(plan.cover)}
        linear = [(bit, int(bool(bit & ones))) for bit in pins]
        for equation in plan.equations:
            restricted = pull(equation, pins)
            linear.append((sum(restricted), int(0 in restricted)))
        space = affine_space(linear, n)
        if space is not None:
            origin, directions, _ = space
            weight = Fraction(2) ** (len(directions) - plan.seeds)
            yield weight, origin, directions


def guard_coordinates(plan, origin, directions):
    n = plan.seeds + len(plan.equations)
    coordinates = {1 << i: ({0} if (origin >> i) & 1 else set()) for i in range(n)}
    for index, direction in enumerate(directions):
        for axis in bitlist(direction):
            coordinates[axis].add(1 << index)
    return tuple(pull(guard, coordinates) for guard in plan.guards)


def conditional_interval(plan, origin, directions, inverse_error):
    dim = len(directions)
    reduced = reduce_pattern(guard_coordinates(plan, origin, directions), plan.target, dim)
    if reduced.impossible:
        return Fraction(0), Fraction(0)
    scale = Fraction(1, 1 << sum(reduced.layers))
    if not reduced.polynomials:
        return scale, scale

    def moment(mask):
        phase = set()
        for bit in bitlist(mask):
            phase ^= reduced.polynomials[bit.bit_length()-1]
        return Fraction(quadratic_gap(phase, (1 << dim)-1), 1 << dim)

    cert = pattern_interval(len(reduced.polynomials), reduced.target, moment, inverse_error)
    return scale * cert.lower, scale * cert.upper


@dataclass
class Report:
    certificate: Certificate
    original_names: int
    retained_names: int
    cover_bits: int
    nonempty_branches: int
    total_weight: Fraction


def checked_budget(circuit, inverse_error, branch_budget):
    if type(inverse_error) is not int or inverse_error < 2:
        raise ValueError('inverse_error must be an integer of at least two')
    if branch_budget is None:
        branch_budget = max(64, 2 * len(circuit) + 1)
    if type(branch_budget) is not int or branch_budget < 1:
        raise ValueError('branch_budget must be a positive integer')
    return branch_budget


def whole_history(compiled, plan, inverse_error, branch_budget):
    bits = plan.cover.bit_count()
    count = 0
    mass = lower = upper = Fraction(0)
    if 1 << bits > branch_budget:
        cert = Certificate('affine branches exceed budget', Fraction(0), Fraction(1))
    else:
        for weight, origin, directions in affine_branches(plan):
            lo, hi = conditional_interval(plan, origin, directions, inverse_error)
            lower += weight * lo
            upper += weight * hi
            mass += weight
            count += 1
        assert mass == 1
        if compiled.flip:
            lower, upper = 1-upper, 1-lower
        cert = Certificate('weighted affine branches', lower, upper)
    return Report(cert, compiled.named_controls, len(plan.equations), bits, count, mass)


def analyze(circuit, output, inverse_error=4, branch_budget=None):
    budget = checked_budget(circuit, inverse_error, branch_budget)
    compiled = compile_joint(circuit, output)
    return whole_history(compiled, make_plan(compiled), inverse_error, budget)


def component_plans(plan):
    """Split parity contributions, allowing the same guard to span many components."""
    names = len(plan.equations)
    compact = Compiled(plan.seeds + names, names, plan.guards + plan.equations, plan.target, False)
    factors = factor_moments(compact)
    components = []
    for part in factors.parts:
        axes = list(bitlist(part.variables))
        coordinates = {axis: {1 << j} for j, axis in enumerate(axes)}
        indices = sorted(part.guards)
        guards = tuple(pull(part.guards[i], coordinates) for i in indices)
        eqs = tuple(pull(eq, coordinates) for eq in part.equations)
        # Restrict the global matching. Each edge belongs entirely to one component.
        cover = sum(1 << j for j, axis in enumerate(axes) if plan.cover & axis)
        local = Plan(len(axes) - len(eqs), eqs, guards, 0, cover)
        components.append((indices, local))
    return factors.constants, components


def solve(circuit, output, inverse_error=4, branch_budget=None):
    """Choose a global branch calculation or multiply independent exact parity means."""
    budget = checked_budget(circuit, inverse_error, branch_budget)
    compiled = compile_joint(circuit, output)
    plan = make_plan(compiled)
    constants, components = component_plans(plan)
    sizes = [1 << local.cover.bit_count() for _, local in components]
    whole_size = 1 << plan.cover.bit_count()
    if whole_size <= min(budget, max(1, sum(sizes))):
        return whole_history(compiled, plan, inverse_error, budget).certificate
    if any(size > budget for size in sizes):
        return Certificate('an independent component exceeds branch budget', Fraction(0), Fraction(1))

    charts = []
    for indices, local in components:
        leaves = [(weight, len(dirs), guard_coordinates(local, origin, dirs))
                  for weight, origin, dirs in affine_branches(local)]
        charts.append((indices, leaves))

    def moment(mask):
        product = (-1) ** ((mask & constants).bit_count() % 2)
        for indices, leaves in charts:
            selected = [j for j, index in enumerate(indices) if mask & (1 << index)]
            if not selected:
                continue
            mean = Fraction(0)
            for weight, dim, guards in leaves:
                phase = set()
                for j in selected:
                    phase ^= guards[j]
                mean += weight * Fraction(quadratic_gap(phase, (1 << dim)-1), 1 << dim)
            product *= mean
            if product == 0:
                break
        return product

    interval = pattern_interval(len(plan.guards), plan.target, moment, inverse_error)
    lo, hi = interval.lower, interval.upper
    if compiled.flip:
        lo, hi = 1-hi, 1-lo
    return Certificate('weighted affine branches within independent components', lo, hi)
