"""Explain the one-coordinate selector outcomes on the Round 29 target circuit.

This diagnostic uses all 128 restrictions of each candidate half-block to
check the sign condition independently of the polynomial-coefficient search.
It first obtains the target blocks by fresh individual quadratic elimination.
"""
from collections import Counter
import json

from bqp_experiment_v5 import binary_kernel
from cancellation_geometry_v17 import qgap, rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_shared import linear_combination, parity, phase_at
from cancellation_geometry_v29_stream import compile_stream


def sign_test(radical, forms):
    """Intersect the affine sign requirements on the common polar kernel."""
    if not radical:
        return 'zero_kernel', None
    width = len(radical)
    pivots = {}
    inconsistent = False
    for matrix, linear in forms:
        coeff = sum((phase_at(matrix, z) ^ parity(linear & z)) << i
                    for i, z in enumerate(radical))
        if not coeff:
            return 'zero_sign_functional', None
        rhs = 1
        while coeff:
            pivot = coeff.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = coeff, rhs
                break
            row, value = pivots[pivot]
            coeff ^= row
            rhs ^= value
        if not coeff and rhs:
            inconsistent = True
    if inconsistent:
        return 'incompatible_sign_equations', None
    x = 0
    for pivot in range(width):
        if pivot in pivots:
            row, rhs = pivots[pivot]
            x |= (rhs ^ parity(x & row)) << pivot
    witness = linear_combination(radical, x)
    assert witness and all(not linear_combination(matrix, witness) and
                           (phase_at(matrix, witness) ^ parity(linear & witness))
                           for matrix, linear in forms)
    return 'certified', witness


def inspect_block(plan, block, forms, dimensions, outcomes, winning_axes):
    d, h = plan.d, 8
    winners = []
    covered_low = set()
    example = None
    for axis in range(h):
        solutions = []
        common = [row for i in range(h) if i != axis
                  for row in rows(plan.matrix_deltas[i], d) if row]
        for val in (0, 1):
            side = [form for a, form in enumerate(forms) if (a >> axis) & 1 == val]
            kernel = list(binary_kernel(common + side[0][0], (1 << d)-1))
            dimensions[len(kernel)] += 1
            status, witness = sign_test(kernel, side)
            outcomes[status] += 1
            if witness is not None:
                solutions.append(witness)
                covered_low.update(a for a in range(1 << h) if ((a >> axis) & 1) == val)
        if len(solutions) == 2:
            winners.append(axis)
            winning_axes[axis] += 1
            if example is None:
                example = dict(high=block, fast_axis=axis, shifts=solutions)
    return tuple(winners), len(covered_low), example


def smallest_radical(forms, indices, d):
    """Choose a coset with few candidate shifts for the complete pair search."""
    smallest = None
    for a in indices:
        rr, linear = forms[a]
        basis = list(binary_kernel(rr, (1 << d)-1))
        if smallest is None or len(basis) < len(smallest[0]):
            smallest = basis, rr, linear
        # Alternating rank is even and a zero signed sum requires nonzero radical.
        if len(basis) == (1 if d % 2 else 2):
            break
    basis, rr, linear = smallest
    candidates = [0]
    for direction in basis:
        candidates += [z ^ direction for z in candidates]
    return [z for z in candidates if phase_at(rr, z) ^ parity(linear & z)]


def unrestricted_pair(forms, d):
    """Find two shifts whose individual valid sets cover the entire block.

    A covering pair must contain at least one valid shift at the first anchor.
    For each such first shift, a second must work at an uncovered anchor. We
    enumerate both finite sets exhaustively. The predicate is tested at all
    remaining cosets; no assumption about a selector decision rule is needed.
    """
    def flips(z, form):
        rr, linear = form
        return (not linear_combination(rr, z) and
                (phase_at(rr, z) ^ parity(linear & z)))

    indices = range(len(forms))
    first_shifts = smallest_radical(forms, indices, d)
    second_trials = 0
    for first in first_shifts:
        uncovered = [a for a in indices if not flips(first, forms[a])]
        if not uncovered:
            return (first, first), len(first_shifts), second_trials
        for second in smallest_radical(forms, uncovered, d):
            second_trials += 1
            if all(flips(second, forms[a]) for a in uncovered):
                assert all(flips(first, f) or flips(second, f) for f in forms)
                return (first, second), len(first_shifts), second_trials
    return None, len(first_shifts), second_trials


def self_test_pairs():
    """Truth-table controls for completeness and the choice-rule distinction."""
    d = 3
    zero_bit = ([0, 4, 2], 1)  # x_1 x_2 + x_0, unique shift 001
    one_bit = ([4, 0, 1], 2)   # x_0 x_2 + x_1, unique shift 010
    sum_bits = ([4, 4, 3], 1)  # (x_0 + x_1) x_2 + x_0, unique shift 011
    linear = ([0, 0, 0], 1)

    def valid_shifts(form):
        rr, coeff = form
        truth = [phase_at(rr, x) ^ parity(coeff & x) for x in range(1 << d)]
        return {z for z in range(1 << d)
                if all(truth[x] != truth[x ^ z] for x in range(1 << d))}

    requiring_three = [zero_bit, one_bit, sum_bits, linear]
    possibilities = list(map(valid_shifts, requiring_three))
    assert possibilities[:3] == [{1}, {2}, {3}]
    assert all(options & {1, 2, 3} for options in possibilities)
    assert unrestricted_pair(requiring_three, d)[0] is None

    # Here the parity of two outer bits chooses between two unique shifts.
    # Both values occur in every single-coordinate half.
    parity_choice = [zero_bit, one_bit, one_bit, zero_bit]
    possibilities = list(map(valid_shifts, parity_choice))
    for axis in (0, 1):
        for bit in (0, 1):
            side = [s for a, s in enumerate(possibilities) if ((a >> axis) & 1) == bit]
            assert not set.intersection(*side)
    first, second = unrestricted_pair(parity_choice, d)[0]
    assert {first, second} == {1, 2}


def diagnose():
    wanted = 280914
    seed, phase, mask, _ = next(case for case in circuit_cases(True) if case[0] == wanted)
    n = mask.bit_count()
    cover, _, _ = coordinate_cover(phase, n)
    space, _ = NullSpaceSearch(phase, n).discover(cover)
    plan = compile_stream(phase, n, space)
    h = 8
    groups = {}
    target = set(range(1 << (plan.k-h)))
    matrix, assignment = plan.initial_matrix, 0
    for flip, linear, c in plan.walk():
        if flip is not None:
            assignment ^= 1 << flip
            matrix ^= plan.matrix_deltas[flip]
        high = assignment >> h
        if high not in target:
            continue
        matrix_rows = rows(matrix, plan.d)
        if qgap(matrix_rows, linear, c):
            target.remove(high)
            groups.pop(high, None)
        else:
            forms = groups.setdefault(high, {})
            forms[assignment & ((1 << h)-1)] = matrix_rows, linear

    dimensions, outcomes, axes = Counter(), Counter(), Counter()
    axis_patterns = Counter()
    coverage = Counter()
    anchor_sizes = Counter()
    total_second_trials = 0
    pair_examples = {}
    first = None
    for block in sorted(target):
        forms = [groups[block][a] for a in range(1 << h)]
        winners, covered, example = inspect_block(plan, block, forms, dimensions, outcomes, axes)
        axis_patterns[winners] += 1
        coverage[covered] += 1
        pair, anchor_size, second_trials = unrestricted_pair(forms, plan.d)
        anchor_sizes[anchor_size] += 1
        total_second_trials += second_trials
        if pair is not None:
            pair_examples[block] = pair
        if first is None and example is not None:
            first = example
    assert sum(outcomes.values()) == len(target) * 2 * h
    result = dict(seed=seed, all_zero_blocks=len(target),
                  complete_blocks=sum(count for winners, count in axis_patterns.items() if winners),
                  common_kernel_dimensions=dict(sorted(dimensions.items())),
                  branch_outcomes=dict(outcomes), winning_axis_counts=dict(sorted(axes.items())),
                  winning_axis_patterns=[dict(axes=pattern, blocks=count)
                                         for pattern, count in sorted(axis_patterns.items())],
                  certified_cosets_per_target_block=dict(sorted(coverage.items())),
                  distinct_certified_cosets=sum(size * count for size, count in coverage.items()),
                  first_example=first,
                  arbitrary_two_shifts={
                      'complete_blocks': len(pair_examples),
                      'anchor_valid_shift_counts': dict(sorted(anchor_sizes.items())),
                      'second_shifts_tested': total_second_trials,
                      'first_example': next(iter(pair_examples.items()), None),
                  })
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    self_test_pairs()
    diagnose()
