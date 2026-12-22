"""Prune certified coordinate halves and integrate the surviving subcube."""
import argparse
import json
from collections import Counter, defaultdict
from statistics import median
from time import perf_counter

from bqp_experiment_v5 import binary_kernel
from cancellation_geometry_v17 import complement, qgap, rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_shared import SharedBlock, linear_combination
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v30_bench import solve
from cancellation_geometry_v30_select import SelectorSearch, add_equations, sign_reverser
from cancellation_geometry_v30_verify import reverses_sign


def find_halves(plan, h, groups=None):
    """Map each slow assignment to certified triples (axis, side, shift)."""
    search = SelectorSearch(plan, h)
    results = {}
    if groups is None:
        groups = range(1 << (plan.k - h))
    for high in groups:
        rr = rows(plan.initial_matrix ^ linear_combination(plan.matrix_deltas[h:], high), plan.d)
        base = search.coefficient(search.base_terms, high)
        singles = [search.coefficient(terms, high) for terms in search.singleton_terms]
        slopes = [value ^ char for value, char in zip(singles, search.characters)]
        hits = []
        for axis, (static, varying) in search.static.items():
            for side in ((0,) if axis is None else (0, 1)):
                pivots = static.copy()
                if side:
                    add_equations(pivots, (slopes[i] ^ search.pair_coeffs[axis][i] for i in varying))
                    matrix = [r ^ s for r, s in zip(rr, search.fast_rows[axis])]
                    shift = sign_reverser(pivots, matrix, base ^ singles[axis])
                else:
                    add_equations(pivots, (slopes[i] for i in varying))
                    shift = sign_reverser(pivots, rr, base)
                if shift is not None:
                    hits.append((axis, side, shift))
            if hits and (hits[-1][0] is None or
                         (len(hits) >= 2 and hits[-1][0] == hits[-2][0])):
                break
        results[high] = hits
    return results


def remainder(h, hits):
    """Intersect the complements of the certified halves. None means empty."""
    free, anchor = (1 << h) - 1, 0
    for axis, side, _ in hits:
        if axis is None or not free & (1 << axis):
            return None
        free ^= 1 << axis
        anchor |= (1 - side) << axis
    return free, anchor


def subcube_setup(plan, free):
    axes = [i for i in range(free.bit_length()) if free & (1 << i)]
    changes = [rows(plan.matrix_deltas[i], plan.d) for i in axes]
    kernel = list(binary_kernel([r for rr in changes for r in rr], (1 << plan.d)-1))
    steps = []
    for step in range(1, 1 << len(axes)):
        j = (step & -step).bit_length() - 1
        steps.append((j, axes[j]))
    return kernel, complement(kernel, plan.d), changes, steps


def integrate(plan, h, hits, observed=None):
    # Recover the absolute ANF for the packed linear term and constant.
    terms = {}
    for axis, word in enumerate(plan.unconditional):
        bit = 1 << axis
        terms[bit] = word
        for others, value in plan.conditional[axis]:
            terms[bit | others] = value
    terms = [(m, v) for m, v in terms.items() if v]
    initial = plan.initial_linear << 1 | plan.initial_constant
    total = visits = 0
    setups = {}
    for high, witnesses in hits.items():
        remaining = remainder(h, witnesses)
        if remaining is None:
            continue
        free, low = remaining
        if free not in setups:
            setups[free] = subcube_setup(plan, free)
        kernel, boundary, changes, steps = setups[free]
        assignment = high << h | low
        matrix = plan.initial_matrix ^ linear_combination(plan.matrix_deltas, assignment)
        block = SharedBlock(matrix, plan.d, kernel, boundary, changes)
        word = initial
        for mask, value in terms:
            if assignment & mask == mask:
                word ^= value
        value = block.gap(word >> 1, word & 1)
        total += value
        if observed is not None:
            observed[assignment] = value
        for j, axis in steps:
            block.flip(j)
            word ^= plan.unconditional[axis]
            for required, coefficient in plan.conditional[axis]:
                if assignment & required == required:
                    word ^= coefficient
            assignment ^= 1 << axis
            value = block.gap(word >> 1, word & 1)
            total += value
            if observed is not None:
                observed[assignment] = value
        visits += 1 + len(steps)
    return total, visits


def verify(plan, h, truth):
    hits = find_halves(plan, h)
    observed = {}
    answer, visits = integrate(plan, h, hits, observed)
    counts = Counter()
    total = assignment = 0
    matrix = plan.initial_matrix
    nonzero = set()
    skips = Counter()
    for bit, linear, constant in plan.walk():
        if bit is not None:
            matrix ^= plan.matrix_deltas[bit]
            assignment ^= 1 << bit
        rr = rows(matrix, plan.d)
        expected = qgap(rr, linear, constant)
        total += expected
        high = assignment >> h
        if expected:
            nonzero.add(high)
        claimed = [z for axis, side, z in hits[high]
                   if axis is None or (assignment >> axis) & 1 == side]
        if claimed:
            assert assignment not in observed and expected == 0
            assert all(reverses_sign(rr, linear, z) for z in claimed)
            skips[high] += 1
        else:
            assert observed[assignment] == expected
    assert answer == total == truth and visits == len(observed)
    counts.update(skips.values())
    return dict(cosets=1 << plan.k, skipped=sum(skips.values()), visited=visits,
                skipped_in_all_zero=sum(n for high, n in skips.items() if high not in nonzero),
                skipped_in_mixed=sum(n for high, n in skips.items() if high in nonzero),
                blocks_by_number_skipped=dict(sorted(counts.items())), gap=truth)


def run(check, repeats):
    for heldout in (False, True):
        for seed, phase, mask, truth in circuit_cases(heldout):
            measurements = defaultdict(list)
            for rep in range(1 if check else repeats):
                start = perf_counter()
                n = mask.bit_count()
                cover, _, _ = coordinate_cover(phase, n)
                space, _ = NullSpaceSearch(phase, n).discover(cover)
                plan = compile_stream(phase, n, space)
                setup = perf_counter() - start
                h = min(8, plan.k)
                if check:
                    print(json.dumps(dict(seed=seed, **verify(plan, h, truth))), flush=True)
                    break
                methods = ['plain', 'one-bit', 'partial', 'direct']
                offset = rep % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    start = perf_counter()
                    if method == 'partial':
                        hits = find_halves(plan, h)
                        search = perf_counter() - start
                        value, _ = integrate(plan, h, hits)
                    else:
                        value, search, _, _ = solve(method, phase, mask, plan, h)
                    elapsed = perf_counter() - start
                    assert value == truth
                    measurements[method].append((elapsed + (0 if method == 'direct' else setup), search))
            for method, times in measurements.items():
                totals, searches = zip(*times)
                print(json.dumps(dict(seed=seed, method=method, total_s=totals,
                                      median_s=median(totals), certificate_s=median(searches),
                                      gap=truth)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    run(args.verify, args.repeats)
