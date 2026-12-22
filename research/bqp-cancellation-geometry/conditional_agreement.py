"""Find affine conditions under which replaying classical gates proves a fixed output."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import normalize
from cancellation_geometry_v17 import insert
from cancellation_geometry_v69 import Certificate
from late_readout import readout_cone


def replay(gates, seeds, output, *, condition=0, value=0, candidates=None):
    """A wire is an XOR of the constant, seed symbols and shared product symbols."""
    wires = {q: 1 << (i+1) for i, q in enumerate(seeds)}
    if condition:
        pivot = condition.bit_length()-1
        wires[seeds[pivot-1]] = condition ^ (1 << pivot) ^ value
    products = {}
    first_product = len(seeds)+1

    def multiply(a, b):
        if candidates is not None:
            for control in (a, b):
                linear = control & ~1
                if linear and linear.bit_length() <= first_product:
                    candidates.add(linear)
        if a == 0 or b == 0 or a ^ b == 1:
            return 0
        if a == 1 or a == b:
            return b
        if b == 1:
            return a
        key = (a, b) if a < b else (b, a)
        if key not in products:
            products[key] = 1 << (first_product + len(products))
        return products[key]

    for name, *qs in gates:
        if name == 'X':
            toggle = 1
        elif name == 'CX':
            toggle = wires.get(qs[0], 0)
        else:
            toggle = multiply(wires.get(qs[0], 0), wires.get(qs[1], 0))
        target = qs[-1]
        wires[target] = wires.get(target, 0) ^ toggle
    return wires.get(output, 0)


@dataclass
class Agreement:
    certificate: Certificate
    seeds: tuple
    # Row = RHS in bit zero, coefficients in bits 1..n in seeds order.
    # equations[b] are necessary for output b. Row 1 means inconsistent.
    equations: tuple


def affine_mass(basis):
    if 0 in basis:  # The lowest-pivot row is exactly the equation 0 = 1.
        return Fraction(0)
    return Fraction(1, 1 << len(basis))


def analyze(circuit, output):
    gates = normalize(circuit, output, 0)
    fair = set()
    start = 0
    while start < len(gates) and gates[start][0] == 'H':
        q = gates[start][1]
        if q in fair:
            return None
        fair.add(q)
        start += 1
    if not fair or any(g[0] == 'H' for g in gates[start:]):
        return None
    # Any reversible prefix confined to the fair register preserves joint uniformity.
    while start < len(gates) and all(q in fair for q in gates[start][1:]):
        start += 1
    gates, needed = readout_cone(gates[start:], output)
    seeds = tuple(sorted(fair & needed))
    candidates = set()
    original = replay(gates, seeds, output, candidates=candidates)
    bases = ({}, {})
    if original <= 1:
        insert(bases[1-original], 1)
    else:
        for mask in sorted(candidates):
            for value in (0, 1):
                bit = replay(gates, seeds, output, condition=mask, value=value)
                if bit <= 1:
                    # Reaching the other output requires the opposite parity value.
                    insert(bases[1-bit], mask | (1-value))
    lower, upper = 1-affine_mass(bases[0]), affine_mass(bases[1])
    cert = Certificate('agreement under affine gate conditions', lower, upper)
    equations = tuple(tuple(basis[p] for p in sorted(basis)) for basis in bases)
    return Agreement(cert, seeds, equations)


def certificate(circuit, output):
    result = analyze(circuit, output)
    if result is not None and result.certificate.label != 'UNRESOLVED':
        return result.certificate
    return None
