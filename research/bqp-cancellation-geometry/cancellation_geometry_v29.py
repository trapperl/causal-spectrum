"""Compare exact signed sums on the same reduced phases and parity spaces."""
import argparse
import json
from collections import Counter
from time import perf_counter

from cancellation_geometry_v6 import exact_from_residues
from cancellation_geometry_v17 import qgap, rows
from cancellation_geometry_v28 import NullSpaceSearch, coset_sum
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v29_update import DynamicQuadratic, PackedDynamicQuadratic, rank_two_factors
from cancellation_geometry_v29_shared import shared_sum


def gray_rebuild(plan, record=None):
    """Update coefficients in Gray order and rebuild the factorization at each step."""
    matrix = plan.initial_matrix
    total = 0
    for axis, linear, constant in plan.walk():
        if axis is not None:
            matrix ^= plan.matrix_deltas[axis]
        value = qgap(rows(matrix, plan.d), linear, constant)
        if record is not None:
            record.append(value)
        total += value
    return total


def gray_update(plan, comparison=None, factorization=DynamicQuadratic):
    """Carry the factorization on rank-two steps and rebuild on higher ranks."""
    matrix = plan.initial_matrix
    state = factorization(plan.d, matrix)
    factors = [rank_two_factors(delta, plan.d) if rank == 2 else None
               for rank, delta in zip(plan.ranks, plan.matrix_deltas)]
    total = 0
    for step, (axis, linear, constant) in enumerate(plan.walk()):
        if axis is not None and plan.matrix_deltas[axis]:
            matrix ^= plan.matrix_deltas[axis]
            state.update(matrix, factors[axis])
        value = state.gap(linear, constant)
        if comparison is not None and value != comparison[step]:
            raise AssertionError(f"Per-coset mismatch at Gray step {step}")
        total += value
    return total


def run(methods, selected, compare=False):
    for heldout in (False, True):
        for seed, phase, mask, truth in circuit_cases(heldout):
            if selected and seed not in selected:
                continue
            start = perf_counter()
            n = mask.bit_count()
            cover, _, _ = coordinate_cover(phase, n)
            space, _ = NullSpaceSearch(phase, n).discover(cover)
            search_s = perf_counter() - start
            start = perf_counter()
            plan = compile_stream(phase, n, space)
            compile_s = perf_counter() - start
            values = None
            if compare:
                values = []
                if gray_rebuild(plan, values) != truth:
                    raise AssertionError(f"Wrong Gray reference at {seed}")
            for method in methods:
                profile = {}
                start = perf_counter()
                if method == 'direct':
                    answer, _, _ = exact_from_residues(phase, mask, max_width=17)
                elif method == 'v28':
                    answer = coset_sum(phase, n, space)
                elif method == 'rebuild':
                    answer = gray_rebuild(plan)
                elif method in ('update', 'packed'):
                    basis = PackedDynamicQuadratic if method == 'packed' else DynamicQuadratic
                    answer = gray_update(plan, values, basis)
                elif method.startswith('shared'):
                    h = int(method.removeprefix('shared'))
                    answer = shared_sum(plan, h, values, profile if compare else None)
                else:
                    raise ValueError(f"Unknown method {method}")
                elapsed = perf_counter() - start
                if answer != truth:
                    raise AssertionError((seed, method, answer, truth))
                total = elapsed
                if method != 'direct':
                    total += search_s
                if method not in ('direct', 'v28'):
                    total += compile_s
                rank_two_steps = sum(1 << (plan.k-i-1)
                                     for i, r in enumerate(plan.ranks) if r == 2)
                checked = compare and (method in ('update', 'packed') or method.startswith('shared'))
                result = dict(seed=seed, heldout=heldout, method=method,
                              dimensions=[n, plan.d, plan.k], cosets=1 << plan.k,
                              rank2_steps=rank_two_steps, search_s=round(search_s, 6),
                              compile_s=round(compile_s, 6), solve_s=round(elapsed, 6),
                              total_s=round(total, 6), gap=answer,
                              per_coset_checked=checked)
                if method.startswith('shared') and compare:
                    width = 1 << min(plan.k, h)
                    counts = [sum(v != 0 for v in values[i:i+width])
                              for i in range(0, len(values), width)]
                    profile['nonzero_cosets_per_block_histogram'] = dict(Counter(counts))
                    result['block_profile'] = profile
                print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--methods', nargs='+',
                        default=['direct', 'v28', 'rebuild', 'update', 'packed', 'shared8'])
    parser.add_argument('--seeds', nargs='*', type=int)
    parser.add_argument('--check-each', action='store_true')
    args = parser.parse_args()
    run(args.methods, args.seeds, args.check_each)
