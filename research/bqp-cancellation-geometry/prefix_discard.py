"""Omit controlled gates using original-prefix probabilities and a strict error budget."""
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from bqp_experiment_v5 import BudgetExceeded, cone, normalize, reference
from cancellation_geometry_v69 import Certificate
from transported_charge import compact_gates


def _probability(gates, output, cap):
    relevant = cone(gates, output)
    sites = sorted({output} | {q for gate in relevant for q in gate[1:]})
    try:
        return reference(compact_gates(relevant, sites), sites.index(output), max_states=cap)[0]
    except BudgetExceeded:
        return None


def _control_mass(prefix, controls, fresh, cap):
    if len(controls) == 1:
        return _probability(prefix, controls[0], cap)
    return _probability(prefix + [('CCX', *controls, fresh)], fresh, cap)


def coherent_charge(mass, scale):
    """Upper-round 2 sqrt(mass) on a rational grid. Every probability error is <= 1."""
    numerator = 4*mass.numerator*scale**2
    root = isqrt(numerator//mass.denominator)
    if root*root*mass.denominator < numerator:
        root += 1
    return min(Fraction(1), Fraction(root, scale))


@dataclass
class DiscardResult:
    residual: list
    omissions: list
    error: Fraction
    certificate: Certificate


def analyze(circuit, output, cap=None):
    gates = normalize(circuit, output, 0)
    if cap is None:
        cap = max(64, 2*len(gates)+1)
    if type(cap) is not int or cap < 1:
        raise ValueError('expected a positive integer state cap')
    fresh = 1+max((q for gate in gates for q in gate[1:]), default=output)
    scale = 1024*(len(gates)+1)
    spent = Fraction(0)
    coherent = False
    kept, omitted = [], []
    for i in reversed(range(len(gates))):
        gate = gates[i]
        if gate[0] in ('CX', 'CCX'):
            mass = _control_mass(gates[:i], gate[1:-1], fresh, cap)
            if mass is not None:
                charge = coherent_charge(mass, scale) if coherent else mass
                if spent+charge < Fraction(1, 8):
                    spent += charge
                    omitted.append((i, mass, charge))
                    continue
        coherent |= gate[0] == 'H'
        kept.append(gate)
    residual = kept[::-1]
    p = _probability(residual, output, cap)
    lo, hi = ((Fraction(0), Fraction(1)) if p is None else
              (max(Fraction(0), p-spent), min(Fraction(1), p+spent)))
    return DiscardResult(residual, omitted[::-1], spent,
                         Certificate('prefix control-mass discard', lo, hi))
