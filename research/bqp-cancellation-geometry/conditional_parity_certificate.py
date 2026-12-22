"""Promise certificates from independent private parities and exceptional affine cases."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from operator import or_

from bqp_experiment_v5 import bitlist
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v69 import Certificate
from joint_pattern import compile_joint


@dataclass
class Report:
    certificate: Certificate
    # (guard index, mask of fair seed axes); indices follow compile_joint's order.
    payloads: tuple


def _guard_data(compiled):
    r = len(compiled.polynomials) - compiled.named_controls
    guards = compiled.polynomials[:r]
    definitions = compiled.polynomials[r:]
    eligible = (1 << (compiled.variables - compiled.named_controls)) - 1
    for eq in definitions:
        eligible &= ~reduce(or_, eq, 0)
    uses = Counter()
    for guard in guards:
        uses.update(bitlist(reduce(or_, guard, 0)))
    private = sum(bit for bit, count in uses.items() if count == 1) & eligible
    return guards, private


def _uniform(compiled, guards, private):
    payloads = []
    for i, guard in enumerate(guards):
        if not guard:
            p = Fraction(int(compiled.flip))
            return Report(Certificate('zero conjunction factor', p, p), tuple(payloads))
        if 0 in guard:
            continue
        # For a quadratic monomial, odd intersection means exactly one
        # chosen endpoint. For a linear monomial its only endpoint is forced.
        candidates = private & reduce(or_, guard, 0)
        if not candidates:
            continue
        system = affine_space(((term & candidates, 1) for term in guard), compiled.variables)
        if system is not None:
            payloads.append((i, system[0] & candidates))

    lower, upper = Fraction(0), Fraction(1, 1 << len(payloads))
    if compiled.flip:
        lower, upper = 1 - upper, 1 - lower
    return Report(Certificate('conditional private parity bound', lower, upper), tuple(payloads))


def analyze(circuit, output):
    """Original homogeneous-parity certificate with its explicit seed masks."""
    compiled = compile_joint(circuit, output)
    return _uniform(compiled, *_guard_data(compiled))


def _weighted(compiled, guards, private):
    seeds = compiled.variables - compiled.named_controls
    originals = (1 << seeds) - 1
    groups = Counter()
    for guard in guards:
        # Use free private bits whose coefficients involve only original
        # conditioning seeds. Leave all remaining terms as an arbitrary offset.
        selected = private & reduce(or_, guard, 0)
        for term in guard:
            hits = term & private
            if hits.bit_count() > 1 or term & ~originals:
                selected &= ~hits
        if not selected:
            continue
        coefficients = {bit: 0 for bit in bitlist(selected)}
        constants = 0
        for term in guard:
            bit = term & selected
            if not bit:
                continue
            if term == bit:
                constants |= bit
            else:
                coefficients[bit] ^= term ^ bit
        equations = ((mask, int(bool(constants & bit))) for bit, mask in coefficients.items())
        solution = affine_space(equations, seeds)
        # None denotes an impossible exception; otherwise RREF identifies the flat.
        flat = None if solution is None else tuple(solution[2])
        groups[flat] += 1

    upper = Fraction(1)
    for flat, count in groups.items():
        exceptional_mass = Fraction(0) if flat is None else Fraction(1, 1 << len(flat))
        bound = exceptional_mass + (1 - exceptional_mass) / (1 << count)
        upper = min(upper, bound)
    lower = Fraction(0)
    if compiled.flip:
        lower, upper = 1 - upper, 1 - lower
    return Certificate('conditional private parities with weighted exceptions', lower, upper)


def decide(circuit, output):
    """Try a uniform certificate, then price shared affine exceptions if needed."""
    compiled = compile_joint(circuit, output)
    guards, private = _guard_data(compiled)
    uniform = _uniform(compiled, guards, private).certificate
    if uniform.label != 'UNRESOLVED':
        return uniform
    return _weighted(compiled, guards, private)
