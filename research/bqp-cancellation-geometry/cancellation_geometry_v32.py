"""Test one sign-reversing translation on a subcube of unopened groups."""
import argparse
import json
from collections import Counter, defaultdict
from statistics import median
from time import perf_counter

from cancellation_geometry_v17 import qgap, rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_shared import linear_combination
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v29_zero import linear_support
from cancellation_geometry_v30_bench import solve
from cancellation_geometry_v30_select import add_equations, quadratic_character, sign_reverser
from cancellation_geometry_v30_verify import reverses_sign
from cancellation_geometry_v31 import find_halves, integrate


class CubeSearch:
    def __init__(self, plan):
        self.plan = plan
        self.terms = linear_support(plan)
        self.changes = [rows(delta, plan.d) for delta in plan.matrix_deltas]
        self.characters = [quadratic_character(rr, (1 << plan.d)-1) for rr in self.changes]
        self.cache = {}

    def witness(self, free, anchor):
        """All unmasked bits are fixed to anchor. Return a translation or None."""
        if free & anchor:
            raise ValueError('anchor must be zero on free positions')
        if free not in self.cache:
            varying = [i for i in range(self.plan.k) if free & (1 << i)]
            static = [0] * self.plan.d
            for i in varying:
                add_equations(static, self.changes[i])
            # A two-free-bit term has no fixed bits because the linear
            # coefficient of a cubic phase has outer degree at most two.
            base_terms, slopes = [], []
            for mask, coeff in self.terms.items():
                part = mask & free
                if not part:
                    base_terms.append((mask, coeff))
                elif part & (part-1):
                    add_equations(static, [coeff])
                else:
                    slopes.append((part.bit_length()-1, mask ^ part, coeff))
            self.cache[free] = static, varying, base_terms, slopes
        static, varying, base_terms, slopes = self.cache[free]
        pivots = static.copy()
        linear = 0
        for mask, coeff in base_terms:
            if mask & anchor == mask:
                linear ^= coeff
        singletons = self.characters.copy()
        for i, mask, coeff in slopes:
            if mask & anchor == mask:
                singletons[i] ^= coeff
        add_equations(pivots, (singletons[i] for i in varying))
        polar = self.plan.initial_matrix ^ linear_combination(self.plan.matrix_deltas, anchor)
        return sign_reverser(pivots, rows(polar, self.plan.d), linear)


def traverse(plan, h, order):
    """Search internal nodes only. Round 31 receives just the surviving leaves."""
    low = (1 << h)-1
    opened, certificates = [], []
    pending = [(((1 << plan.k)-1) ^ low, 0)]
    trials = 0
    search = CubeSearch(plan) if plan.k > h else None
    while pending:
        free, anchor = pending.pop()
        if not free:
            opened.append(anchor >> h)
            continue
        trials += 1
        z = search.witness(free | low, anchor)
        if z is not None:
            certificates.append((free, anchor, z))
            continue
        bit = 1 << (free.bit_length()-1) if order == 'descending' else free & -free
        pending.extend(((free ^ bit, anchor | bit), (free ^ bit, anchor)))
    return opened, certificates, trials


def edge_audit(plan, h):
    """Every coordinate subcube spanning multiple groups contains a one-bit edge."""
    search = CubeSearch(plan)
    low = (1 << h)-1
    union = set()
    accepted = set()
    hits = trials = 0
    for i in range(h, plan.k):
        bit = 1 << i
        for high in range(1 << (plan.k-h)):
            anchor = high << h
            if anchor & bit:
                continue
            trials += 1
            if search.witness(low | bit, anchor) is not None:
                hits += 1
                accepted.add((bit, anchor))
                union.update((high, high ^ (bit >> h)))
    # A successful cube has successful parallel faces. Join certified
    # siblings and retest the parent for a single common witness.
    sizes = {}
    tested_parents = 0
    largest = []
    while accepted:
        size = 1 << next(iter(accepted))[0].bit_count()
        sizes[size] = len(accepted)
        largest = sorted(accepted)
        candidates = set()
        for mask, anchor in accepted:
            for i in range(h, plan.k):
                bit = 1 << i
                if (anchor | mask) & bit:
                    continue
                if (mask, anchor | bit) in accepted:
                    candidates.add((mask | bit, anchor))
        tested_parents += len(candidates)
        accepted = {(mask, anchor) for mask, anchor in candidates
                    if search.witness(low | mask, anchor) is not None}
    witnesses = [(mask, anchor, search.witness(mask | low, anchor)) for mask, anchor in largest]
    checks = 0
    if witnesses:
        label = 0
        matrix = plan.initial_matrix
        for bit, linear, _ in plan.walk():
            if bit is not None:
                label ^= 1 << bit
                matrix ^= plan.matrix_deltas[bit]
            for mask, anchor, z in witnesses:
                if label & ~(mask | low) == anchor:
                    assert reverses_sign(rows(matrix, plan.d), linear, z)
                    checks += 1
        assert checks == len(largest) * max(sizes) * (1 << h)
    return dict(largest_witnesses=witnesses, largest_witness_checks=checks, edges_tested=trials, certified_edges=hits, groups_on_certified_edges=len(union),
                certified_cubes_by_group_count=sizes, candidate_parents_tested=tested_parents)


def verify(plan, h, truth):
    gap_by_label = {}
    matrix = plan.initial_matrix
    label = 0
    for bit, linear, constant in plan.walk():
        if bit is not None:
            label ^= 1 << bit
            matrix ^= plan.matrix_deltas[bit]
        gap_by_label[label] = qgap(rows(matrix, plan.d), linear, constant)
    assert sum(gap_by_label.values()) == truth
    result = {}
    for order in ('descending', 'ascending'):
        opened, certs, trials = traverse(plan, h, order)
        by_group = {}
        histogram = Counter()
        for free, anchor, z in certs:
            histogram[1 << free.bit_count()] += 1
            sub = free
            while True:
                group = (anchor | sub) >> h
                assert group not in by_group
                by_group[group] = z
                if not sub:
                    break
                sub = (sub-1) & free
        assert set(opened).isdisjoint(by_group)
        assert len(set(opened)) + len(by_group) == 1 << (plan.k - h)
        hits = find_halves(plan, h, opened)
        observed = {}
        total, _ = integrate(plan, h, hits, observed)
        assert total == truth
        label = 0
        matrix = plan.initial_matrix
        for bit, linear, _ in plan.walk():
            if bit is not None:
                label ^= 1 << bit
                matrix ^= plan.matrix_deltas[bit]
            if label >> h in by_group:
                assert reverses_sign(rows(matrix, plan.d), linear, by_group[label >> h])
            assert observed.get(label, 0) == gap_by_label[label]
        result[order] = dict(opened=len(opened), unopened=len(by_group), trials=trials,
                             subtree_sizes=dict(histogram), evaluated=len(observed))
    return dict(groups=1 << (plan.k-h), cosets=1 << plan.k, gap=truth, **result, **edge_audit(plan,h))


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
                    print(json.dumps(dict(seed=seed, **verify(plan,h,truth))), flush=True)
                    break
                methods = ['round31', 'descending', 'ascending', 'direct']
                offset = rep % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    start = perf_counter()
                    if method == 'direct':
                        answer, *_ = solve(method, phase, mask, plan, h)
                    else:
                        opened = None
                        if method != 'round31':
                            opened, _, _ = traverse(plan, h, method)
                        hits = find_halves(plan, h, opened)
                        answer, _ = integrate(plan, h, hits)
                    elapsed = perf_counter()-start
                    assert answer == truth
                    measurements[method].append(elapsed + (setup if method != 'direct' else 0))
            for method, times in measurements.items():
                print(json.dumps(dict(seed=seed, method=method, samples_s=times,
                                      median_s=median(times), gap=truth)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('repeats must be positive')
    run(args.verify, args.repeats)
