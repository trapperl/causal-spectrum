"""Benchmark whole-block pruning on exact circuit residuals from Round 29."""
import argparse
import json
from statistics import median
from time import perf_counter

from bqp_experiment_v5 import binary_kernel
from cancellation_geometry_v6 import exact_from_residues
from cancellation_geometry_v17 import complement, rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_shared import SharedBlock, linear_combination, shared_sum
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v30_select import selector_certificates


def slow_coefficients(plan, h):
    """ANF of the packed linear and constant terms at fast assignment zero."""
    terms = {}
    for axis in range(h, plan.k):
        bit = 1 << axis
        terms[bit >> h] = plan.unconditional[axis]
        for other, word in plan.conditional[axis]:
            if other & ((1 << h) - 1) == 0:
                terms[(bit | other) >> h] = word
    return tuple((term, word) for term, word in terms.items() if word)


def sum_remaining(plan, h, skipped):
    """Enter each surviving block at fast assignment zero, then walk it in Gray order."""
    fast = [rows(delta, plan.d) for delta in plan.matrix_deltas[:h]]
    kernel = list(binary_kernel([row for rr in fast for row in rr], (1 << plan.d) - 1))
    boundary = complement(kernel, plan.d)
    slow_terms = slow_coefficients(plan, h)
    slow_deltas = plan.matrix_deltas[h:]
    initial_word = (plan.initial_linear << 1) | plan.initial_constant
    # Coordinate and prior fast assignment are identical across all blocks.
    steps = []
    for step in range(1, 1 << h):
        previous = step - 1
        axis = (step & -step).bit_length() - 1
        steps.append((axis, previous ^ (previous >> 1)))

    total = 0
    for high in range(1 << (plan.k - h)):
        if high in skipped:
            continue
        matrix = plan.initial_matrix ^ linear_combination(slow_deltas, high)
        block = SharedBlock(matrix, plan.d, kernel, boundary, fast)
        word = initial_word
        for term, coefficient in slow_terms:
            if (term & high) == term:
                word ^= coefficient
        total += block.gap(word >> 1, word & 1)
        offset = high << h
        for axis, previous in steps:
            block.flip(axis)
            assignment = offset | previous
            word ^= plan.unconditional[axis]
            for required, coefficient in plan.conditional[axis]:
                if (required & assignment) == required:
                    word ^= coefficient
            total += block.gap(word >> 1, word & 1)
    return total


def solve(method, phase, mask, plan, width):
    """Time discovery anew on each call and solve every uncertified block."""
    certificates = {}
    cert_seconds = 0.0
    if method in ('fixed', 'one-bit'):
        start = perf_counter()
        certificates = selector_certificates(plan, width, allow_split=(method == 'one-bit'))
        cert_seconds = perf_counter() - start
    if method == 'direct':
        answer, _, _ = exact_from_residues(phase, mask, max_width=17)
    elif method == 'round29':
        answer = shared_sum(plan, width)
    else:
        answer = sum_remaining(plan, width, certificates)
    fixed = sum(axis is None for axis, _, _ in certificates.values())
    return answer, cert_seconds, fixed, len(certificates) - fixed


def run(seeds, methods, repeats, block_bits):
    wanted = set(seeds or ())
    suites = (False, True)
    if wanted:
        suites = sorted({seed >= 280000 for seed in wanted})
    for heldout in suites:
        for seed, phase, mask, truth in circuit_cases(heldout):
            if seeds and seed not in wanted:
                continue
            n = mask.bit_count()
            output = {method: [] for method in methods}
            for repeat in range(repeats):
                start = perf_counter()
                cover, _, _ = coordinate_cover(phase, n)
                space, _ = NullSpaceSearch(phase, n).discover(cover)
                plan = compile_stream(phase, n, space)
                setup = perf_counter() - start
                width = min(plan.k, block_bits)
                # Rotate method order. All grouped methods pay the measured chart setup.
                offset = repeat % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    start = perf_counter()
                    value, cert_s, fixed, split = solve(method, phase, mask, plan, width)
                    solve_s = perf_counter() - start
                    if value != truth:
                        raise AssertionError((seed, method, repeat, value, truth))
                    chart_s = 0.0 if method == 'direct' else setup
                    results = output[method]
                    counts = (fixed, split)
                    if results and results[-1]['counts'] != counts:
                        raise AssertionError(f"changed certificate counts on repeat {repeat}")
                    results.append(dict(solve_s=solve_s, certificate_s=cert_s, chart_s=chart_s,
                                        total_s=solve_s + chart_s, counts=counts))
            for method, results in output.items():
                report = dict(seed=seed, heldout=heldout, method=method, repeats=repeats,
                              dimensions=[n, plan.d, plan.k], block_bits=width,
                              blocks=1 << (plan.k - width), gap=truth,
                              fixed=results[-1]['counts'][0], split=results[-1]['counts'][1])
                for field in ('solve_s', 'certificate_s', 'chart_s', 'total_s'):
                    times = [sample[field] for sample in results]
                    report['median_' + field] = round(median(times), 6)
                    report[field] = [round(x, 6) for x in times]
                print(json.dumps(report), flush=True)
            wanted.discard(seed)
            if seeds and not wanted:
                return
    if wanted:
        raise ValueError(f'No nonempty residual for seeds {sorted(wanted)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', help='default: all nine nonempty residuals')
    parser.add_argument('--methods', nargs='+', choices=('direct', 'round29', 'plain', 'fixed', 'one-bit'),
                        default=['direct', 'round29', 'plain', 'fixed', 'one-bit'])
    parser.add_argument('--block-bits', type=int, default=8)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or args.block_bits < 0 or len(args.methods) != len(set(args.methods)):
        parser.error('use positive repeats, nonnegative block width and distinct methods')
    run(args.seeds, args.methods, args.repeats, args.block_bits)
