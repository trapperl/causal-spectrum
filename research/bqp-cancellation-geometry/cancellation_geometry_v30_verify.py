"""Check each proposed block certificate against actual quadratic restrictions."""
import argparse
import json
from collections import Counter

from cancellation_geometry_v17 import qgap, rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v30_select import selector_certificates


def reverses_sign(matrix_rows, linear, shift):
    """The derivative in this direction must have zero slope and constant one."""
    if not 0 < shift < (1 << len(matrix_rows)):
        return False
    constant = (linear & shift).bit_count()
    for i, row in enumerate(matrix_rows):
        if (row & shift).bit_count() & 1:
            return False
        if shift & (1 << i):
            # Count each quadratic monomial once, from the higher coordinate.
            constant += (row & shift & ((1 << i) - 1)).bit_count()
    return bool(constant & 1)


def check_case(plan, truth, h):
    fixed = selector_certificates(plan, h, allow_split=False)
    found = selector_certificates(plan, h)
    retained = {high for high, (axis, _, _) in found.items() if axis is None}
    if retained != set(fixed):
        raise AssertionError("The two searches disagree about the fixed certificates")
    blocks = 1 << (plan.k - h)
    if any(high < 0 or high >= blocks for high in found):
        raise AssertionError("Invalid block")
    nonzero_blocks = set()
    matrix = plan.initial_matrix
    assignment = total = checked = 0
    used_axes = Counter()
    split_example = None
    for high, (axis, left, right) in sorted(found.items()):
        if axis is None:
            if left != right:
                raise AssertionError("A fixed certificate must specify one shift")
        else:
            if not 0 <= axis < h or left == right:
                raise AssertionError("Invalid split certificate")
            used_axes[axis] += 1
            if split_example is None:
                split_example = dict(slow_assignment=high, fast_axis=axis,
                                     shift_if_zero=left, shift_if_one=right)
    for bit, linear, constant in plan.walk():
        if bit is not None:
            assignment ^= 1 << bit
            matrix ^= plan.matrix_deltas[bit]
        matrix_rows = rows(matrix, plan.d)
        high = assignment >> h
        value = qgap(matrix_rows, linear, constant)
        total += value
        if value:
            nonzero_blocks.add(high)
        if high in found:
            axis, left, right = found[high]
            shift = right if axis is not None and assignment & (1 << axis) else left
            if value or not reverses_sign(matrix_rows, linear, shift):
                raise AssertionError(f"Failed witness in block {high} at assignment {assignment}")
            checked += 1
    if total != truth or checked != len(found) * (1 << h):
        raise AssertionError("Wrong signed gap or an incomplete traversal")
    return dict(block_bits=h, blocks=blocks, cosets=1 << plan.k, gap=total,
                all_zero=blocks-len(nonzero_blocks), fixed=len(fixed),
                split_only=len(found)-len(fixed), certified=len(found),
                coset_signs_checked=checked, split_axes=dict(sorted(used_axes.items())),
                split_example=split_example)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block-bits', type=int, default=8)
    parser.add_argument('--seeds', type=int, nargs='+')
    args = parser.parse_args()
    if args.block_bits < 0:
        parser.error('--block-bits must be nonnegative')
    missing = set(args.seeds or [])
    for heldout in (False, True):
        for seed, phase, mask, truth in circuit_cases(heldout):
            if args.seeds and seed not in missing:
                continue
            n = mask.bit_count()
            cover, _, _ = coordinate_cover(phase, n)
            space, _ = NullSpaceSearch(phase, n).discover(cover)
            plan = compile_stream(phase, n, space)
            result = check_case(plan, truth, min(args.block_bits, plan.k))
            print(json.dumps(dict(seed=seed, heldout=heldout, **result)), flush=True)
            missing.discard(seed)
    if missing:
        parser.error(f'Unknown or preprocessed-away seeds: {sorted(missing)}')


if __name__ == '__main__':
    main()
