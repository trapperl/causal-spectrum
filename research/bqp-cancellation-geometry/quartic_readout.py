"""Exact two-phase readout with a cubic first phase and a quartic second phase."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import bitlist, parity
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import span
from cancellation_geometry_v22 import hyperplane
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v47 import minimum_cuts
from cancellation_geometry_v59 import signed_overlap


@dataclass(frozen=True)
class Result:
    probability: Fraction
    masks: tuple
    max_difference_dimension: int
    quadratic_sums: int


def cells(phase, live, masks, depth=0, label=0):
    if depth == len(masks):
        yield label, phase
        return
    # Round 47 returns each later mask without earlier pivots. After
    # substitution the remaining physical coordinates retain their labels.
    for value, (restricted, free) in enumerate(hyperplane(phase, live, masks[depth])):
        yield from cells(restricted, free, masks, depth+1, label | (value << depth))


def solve_phases(first, second, n, shift, offset=False, max_k=2, max_d=None):
    if n < 1 or shift < 0 or shift >= 1 << n:
        raise ValueError('invalid data width or readout mask')
    if max_k < 0 or (max_d is not None and max_d < 0):
        raise ValueError('negative evaluation budget')
    for phase, limit in ((first, 3), (second, 4)):
        if any(m < 0 or m.bit_length() > n or m.bit_count() > limit for m in phase):
            raise Unsupported('phase outside the supported degree or data width')
    readout = derivative(second, shift)
    masks = minimum_cuts(readout, n, max_k)
    if masks is None:
        raise Unsupported('no quadratic restriction within selector budget')
    twists = span(masks)
    total = Fraction(0)
    largest = count = 0
    for label, quadratic in cells(readout, (1 << n)-1, masks):
        assert all(term.bit_count() <= 2 for term in quadratic)
        for frequency, twist in enumerate(twists):
            weight = quadratic.symmetric_difference(bitlist(twist))
            term, dimension, sums = signed_overlap(first, weight, n, shift, max_d)
            total += -term if parity(frequency & label) else term
            largest = max(largest, dimension or 0)
            count += sums
    expectation = total / len(twists)
    probability = (1 + (expectation if offset else -expectation))/2
    assert 0 <= probability <= 1
    return Result(probability, masks, largest, count)


def solve(circuit, output, max_k=2, max_d=None):
    for data, prefix, mark1, middle, mark2, shift, offset in phase_blocks(circuit, output):
        try:
            n = len(data)
            first = predicate(data, prefix[n:], mark1)
            second = predicate(data, middle, mark2)
            s = sum(1 << i for i, wire in enumerate(data) if wire in shift)
            return solve_phases(first, second, n, s, offset, max_k, max_d)
        except Unsupported:
            continue
    raise Unsupported('no supported two-phase layout within the supplied budgets')
