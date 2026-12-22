"""Discover inner flips at sparse probes; derive their slow-label domains."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from statistics import median
from time import perf_counter

from cancellation_geometry_v17 import rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_shared import linear_combination, phase_at, parity
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v30_bench import solve
from cancellation_geometry_v30_verify import reverses_sign
from cancellation_geometry_v31 import find_halves, integrate
from cancellation_geometry_v32 import CubeSearch


def affine_space(equations, n):
    """Binary affine equations -> origin, free directions, reduced equations."""
    pivots = {}
    for mask, rhs in equations:
        while mask:
            i = mask.bit_length()-1
            if i not in pivots:
                pivots[i] = (mask,rhs)
                break
            row, value = pivots[i]
            mask ^= row
            rhs ^= value
        else:
            if rhs:
                return None
    for i in sorted(pivots):
        row, value = pivots[i]
        for j in pivots:
            if j > i and (pivots[j][0] >> i) & 1:
                m, r = pivots[j]
                pivots[j] = m ^ row, r ^ value
    origin = sum(rhs << i for i, (_,rhs) in pivots.items())
    basis = []
    for j in range(n):
        if j not in pivots:
            basis.append((1 << j) | sum(((row >> j) & 1) << i
                                        for i,(row,_) in pivots.items()))
    return origin, basis, list(sorted(pivots.values()))


def flip_domain(plan, h, z, matrices, terms):
    """Return the full valid affine domain, or None for empty/nonlinear."""
    n = plan.k-h
    images = [linear_combination(rr,z) for rr in matrices]
    if any(images[1:h+1]):
        return None
    eq = []
    for i in range(plan.d):
        mask = sum(((v >> i) & 1) << j for j,v in enumerate(images[h+1:]))
        eq.append((mask, (images[0] >> i) & 1))
    # Sign of the translation has outer degree at most two.
    sign = {m for m, v in terms.items() if parity(v & z)}
    for i, rr in enumerate(matrices):
        if phase_at(rr,z):
            sign.symmetric_difference_update([0 if i == 0 else 1 << (i-1)])
    low = (1 << h)-1
    slopes = defaultdict(list)
    constant = []
    for mask in sign:
        fast = mask & low
        if fast.bit_count() > 1:
            return None
        if fast:
            slopes[fast].append(mask >> h)
        else:
            constant.append(mask >> h)
    for terms_for_bit in slopes.values():
        eq.append((sum(terms_for_bit), int(0 in terms_for_bit)))
    space = affine_space(eq,n)
    if space is None:
        return None
    origin, basis, _ = space

    def evaluate(a):
        return sum(a & m == m for m in constant) % 2

    c = evaluate(origin)
    slopes = [evaluate(origin ^ v) ^ c for v in basis]
    for i,j in combinations(range(len(basis)),2):
        if evaluate(origin ^ basis[i] ^ basis[j]) != c ^ slopes[i] ^ slopes[j]:
            return None
    # Each basis vector has its unique nonpivot bit. Recover its index
    # from the pivot set, since pivot bits can be lower than that bit.
    pivots = {mask.bit_length()-1 for mask,_ in space[2]}
    free_indices = [i for i in range(n) if i not in pivots]
    eq.append((sum(s << i for i,s in zip(free_indices,slopes)), 1 ^ c))
    return affine_space(eq,n)


def discover(plan,h):
    n = plan.k-h
    if n == 0:
        return {}, {}, 0
    search = CubeSearch(plan)
    matrices = [rows(m,plan.d) for m in (plan.initial_matrix, *plan.matrix_deltas)]
    probes = [0] + [1 << i for i in range(n)]
    candidates = {search.witness((1<<h)-1,high<<h) for high in probes} - {None}
    rules = {}
    covered = {}
    for z in sorted(candidates):
        space = flip_domain(plan,h,z,matrices,search.terms)
        if space is None:
            continue
        origin,basis,eq = space
        rules[z] = eq
        labels = [origin]
        for v in basis:
            labels += [a^v for a in labels]
        for a in labels:
            covered.setdefault(a,z)
    return covered,rules,len(probes)


def run(check,repeats):
    for heldout in (False, True):
        for seed,phase,mask,truth in circuit_cases(heldout):
            times = defaultdict(list)
            for r in range(1 if check else repeats):
                start = perf_counter()
                n = mask.bit_count()
                cover,_,_ = coordinate_cover(phase,n)
                space,_ = NullSpaceSearch(phase,n).discover(cover)
                plan = compile_stream(phase,n,space)
                h = min(8,plan.k)
                setup = perf_counter()-start
                methods = ['domain','round31','direct']
                for method in (['domain'] if check else methods[r%3:] + methods[:r%3]):
                    start = perf_counter()
                    if method == 'direct':
                        value,*_ = solve(method,phase,mask,plan,h)
                    else:
                        if method == 'domain':
                            covered,rules,probes = discover(plan,h)
                            groups = [i for i in range(1 << (plan.k-h)) if i not in covered]
                        else:
                            groups = None
                        hits = find_halves(plan,h,groups)
                        value,_ = integrate(plan,h,hits)
                    elapsed = perf_counter()-start
                    assert value == truth
                    times[method].append(elapsed + (0 if method=='direct' else setup))
                if check:
                    label = checks = 0
                    matrix = plan.initial_matrix
                    for bit,linear,_ in plan.walk():
                        if bit is not None:
                            label ^= 1<<bit
                            matrix ^= plan.matrix_deltas[bit]
                        high = label>>h
                        for z,eq in rules.items():
                            predicted = all(parity(m&high)==b for m,b in eq)
                            if predicted:
                                assert reverses_sign(rows(matrix,plan.d),linear,z)
                                checks += 1
                    # Time just discovery, including expansion of the rules into labels.
                    discovery_times = []
                    for _ in range(7):
                        start = perf_counter()
                        repeated = discover(plan,h)
                        discovery_times.append(perf_counter()-start)
                        assert repeated == (covered,rules,probes)
                    probed = {0} | {1 << i for i in range(plan.k-h)} if probes else set()
                    print(json.dumps(dict(seed=seed,groups=1<<(plan.k-h),covered=len(covered),
                                          covered_unprobed=len(set(covered)-probed),
                                          discovery_median_s=median(discovery_times),
                                          probes=probes,rules=rules,checks=checks,gap=truth)),flush=True)
            if not check:
                for m,t in times.items():
                    print(json.dumps(dict(seed=seed,method=m,samples=t,median_s=median(t))),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.repeats<1:
        p.error('repeats must be positive')
    run(args.verify,args.repeats)
