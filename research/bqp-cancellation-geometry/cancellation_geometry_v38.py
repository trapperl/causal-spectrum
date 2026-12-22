"""Exact affine sign-reversing translations for cubic phases on a chart."""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from math import comb
import json
from random import Random
from statistics import median
from time import perf_counter

from bqp_experiment_v5 import bitlist
from cancellation_geometry_v17 import qgap, rows
from cancellation_geometry_v28 import NullSpaceSearch
from cancellation_geometry_v28_cases import circuit_cases
from cancellation_geometry_v28_cover import coordinate_cover
from cancellation_geometry_v29_shared import linear_combination, parity, phase_at
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v29_zero import linear_support
from cancellation_geometry_v30_check import oracle
from cancellation_geometry_v30_select import quadratic_character
from cancellation_geometry_v30_verify import reverses_sign
from cancellation_geometry_v33 import affine_space


def probe_form(plan, terms, label):
    packed = plan.initial_matrix ^ linear_combination(plan.matrix_deltas,label)
    linear = 0
    for mask, coeff in terms.items():
        if label & mask == mask:
            linear ^= coeff
    return rows(packed,plan.d), linear


@lru_cache(maxsize=None)
def labels_of_weight(h, weight):
    return tuple(sum(1<<i for i in subset) for subset in combinations(range(h),weight))


def evaluate(formula, label, degree=1, h=None):
    base, columns = formula
    if degree==1:
        return base ^ linear_combination(columns,label)
    result = base ^ linear_combination(columns[:h],label)
    for m,z in zip(labels_of_weight(h,2),columns[h:]):
        if label & m == m:
            result ^= z
    return result


def submasks(mask):
    sub=mask
    while True:
        yield sub
        if not sub:
            break
        sub=(sub-1)&mask


@lru_cache(maxsize=None)
def interpolation(h, degree, low):
    # A polynomial coefficient at S is the xor of values on T subset S.
    # Count how many allowed supersets S of T are contained in low.
    weight=low.bit_count()
    block=0
    selected=[]
    for t in range(min(degree,h)+1):
        labels=labels_of_weight(h,t)
        if sum(comb(weight-t,j) for j in range(degree-t+1)) % 2:
            selected.extend(block+i for i,m in enumerate(labels) if low&m==m)
        block+=len(labels)
    return tuple(selected)


def discover(plan, terms, h, high, degree=1):
    """Interpolate translations of bounded degree, solving all free bits exactly."""
    offset = high << h
    probes = 0
    origins = []
    columns = []
    dim = 0
    mask = (1<<plan.d)-1
    initial = [m for w in range(min(h,degree)+1) for m in labels_of_weight(h,w)]
    for low in initial:
        rr, linear = probe_form(plan,terms,offset|low)
        probes += 1
        character = linear ^ quadratic_character(rr,mask)
        space = affine_space([(row,0) for row in rr]+[(character,1)],plan.d)
        if space is None:
            return None, probes
        origin, basis, _ = space
        origins.append(origin)
        columns.append([(1<<(dim+j),v) for j,v in enumerate(basis)])
        dim += len(basis)

    # Polar identities have degree <= r+1; signs have degree <= 2r+1.
    pivots = {}
    for weight in range(degree+1,min(h,2*degree+1)+1):
        for low in labels_of_weight(h,weight):
            rr, linear = probe_form(plan,terms,offset|low)
            probes += 1
            anchors = interpolation(h,degree,low)
            base = 0
            active = []
            for i in anchors:
                base ^= origins[i]
                active.extend(columns[i])
            if not active:
                if not reverses_sign(rr,linear,base):
                    return None, probes
                continue
            character = linear ^ quadratic_character(rr,mask)
            conditions = [(character,1)]
            if weight == degree+1:
                conditions.extend((row,0) for row in rr if row)
            for row, target in conditions:
                lhs = sum(bit for bit,v in active if parity(row & v))
                rhs = target ^ parity(row & base)
                while lhs:
                    i = lhs.bit_length()-1
                    if i not in pivots:
                        pivots[i] = lhs,rhs
                        break
                    other,value = pivots[i]
                    lhs ^= other
                    rhs ^= value
                else:
                    if rhs:
                        return None, probes
    solution = 0
    for i,(lhs,rhs) in sorted(pivots.items()):
        if parity(lhs & solution) ^ rhs:
            solution |= 1<<i
    values = origins.copy()
    for i, terms_for_anchor in enumerate(columns):
        for bit,v in terms_for_anchor:
            if bit & solution:
                values[i] ^= v
    by_label=dict(zip(initial,values))
    coeffs=[]
    for label in initial[1:]:
        coeff=0
        for sub in submasks(label):
            coeff ^= by_label[sub]
        coeffs.append(coeff)
    return (values[0], coeffs), probes


def case(seed, degree):
    heldout = seed >= 280000
    _,phase,mask,truth = next(c for c in circuit_cases(heldout) if c[0]==seed)
    n = mask.bit_count()
    cover,_,_ = coordinate_cover(phase,n)
    space,_ = NullSpaceSearch(phase,n).discover(cover)
    plan = compile_stream(phase,n,space)
    h = min(8,plan.k)
    terms = linear_support(plan)
    groups = 1<<(plan.k-h)
    probes = Counter()
    found = {}
    start = perf_counter()
    for high in range(groups):
        formula, count = discover(plan,terms,h,high,degree)
        probes[count] += 1
        if formula is not None:
            found[high] = formula
    seconds = perf_counter()-start

    # Independent full walk, excluded from discovery and its timing.
    label = gap = checks = 0
    matrix = plan.initial_matrix
    nonzero_groups = set()
    distinct = {high:set() for high in found}
    for bit,linear,constant in plan.walk():
        if bit is not None:
            label ^= 1<<bit
            matrix ^= plan.matrix_deltas[bit]
        rr = rows(matrix,plan.d)
        value = qgap(rr,linear,constant)
        high = label>>h
        gap += value
        if value:
            nonzero_groups.add(high)
        if high in found:
            z = evaluate(found[high],label & ((1<<h)-1),degree,h)
            assert value == 0 and reverses_sign(rr,linear,z)
            checks += 1
            distinct[high].add(z)
    assert gap == truth and checks == len(found)*(1<<h)
    print(json.dumps(dict(seed=seed,groups=groups,all_zero=groups-len(nonzero_groups),
                          degree=degree, certified=len(found), distinct_shift_histogram=dict(Counter(map(len,distinct.values()))),
                          discovery_s=seconds,probes_histogram=probes,member_checks=checks,
                          exact_gap=gap,formulas=found)),flush=True)


def family(h, chained=False):
    # u + sum_i w_i(v_i + a_i u); for the negative control the second
    # constraint is w_1(v_1 + a_1 v_0), forcing the product a_0*a_1.
    d=2*h+1
    phase={1}
    for i in range(h):
        w,v,a=1<<(1+h+i),1<<(1+i),1<<(d+i)
        source=2 if chained and i==1 else 1
        phase.update([w|v,w|a|source])
    return compile_stream(phase,d+h,list(bitlist((1<<d)-1)))


def scaling():
    for h in (4,5,6,7,8,9,10,12,16,20):
        times=[]
        for _ in range(3):
            labels_of_weight.cache_clear()
            interpolation.cache_clear()
            start=perf_counter()
            plan=family(h)
            formula,probes=discover(plan,linear_support(plan),h,0)
            times.append(perf_counter()-start)
            # Translate chart ordering back to the known generator coordinates.
            expected=[1<<(axis.bit_length()-plan.d) for axis in plan.outer_axes]
            assert formula == (1,expected)
        print(json.dumps(dict(outer=h,inner=plan.d,cases=1<<h,probes=probes,
                              stored_masks=h+1,dense_bits=(h+1)*plan.d,
                              median_s=median(times),samples=times)),flush=True)


def target_scale():
    seed=280914
    _,phase,mask,truth=next(c for c in circuit_cases(True) if c[0]==seed)
    n=mask.bit_count()
    cover,_,_=coordinate_cover(phase,n)
    basis,_=NullSpaceSearch(phase,n).discover(cover)
    plan=compile_stream(phase,n,basis)
    terms=linear_support(plan)
    target=set(range(1<<(plan.k-8)))
    a=total=0
    matrix=plan.initial_matrix
    for bit,linear,constant in plan.walk():
        if bit is not None:
            a ^= 1<<bit
            matrix ^= plan.matrix_deltas[bit]
        value=qgap(rows(matrix,plan.d),linear,constant)
        if value:
            target.discard(a>>8)
        total+=value
    assert total==truth and len(target)==64
    for h in range(4,9):
        groups=sorted((high<<(8-h)) | sub for high in target for sub in range(1<<(8-h)))
        for degree in (1,2):
            labels_of_weight.cache_clear()
            interpolation.cache_clear()
            start=perf_counter()
            found={}
            total_probes=0
            for high in groups:
                formula,probes=discover(plan,terms,h,high,degree)
                total_probes+=probes
                if formula is not None:
                    found[high]=formula
            elapsed=perf_counter()-start
            checks=0
            for high,formula in found.items():
                for low in range(1<<h):
                    rr,linear=probe_form(plan,terms,(high<<h)|low)
                    assert reverses_sign(rr,linear,evaluate(formula,low,degree,h))
                    checks+=1
            print(json.dumps(dict(seed=seed,h=h,degree=degree,group_size=1<<h,groups=len(groups),
                                  certified=len(found),checks=checks,total_probes=total_probes,
                                  discovery_s=elapsed)),flush=True)

def tests():
    rng=Random(3801)
    counts=Counter()
    for d in (1,2,3):
        inner=[1<<i for i in range(d)]
        for h in range(3):
            variables=d+h
            terms=[m for m in range(1<<variables) if m.bit_count()<=3
                   and (m&((1<<d)-1)).bit_count()<=2]
            for _ in range(28):
                phase=[m for m in terms if rng.randrange(4)==0]
                plan=compile_stream(phase,variables,inner)
                valid,_=oracle(phase,plan)
                possible=any(all(valid[a] & (1<<evaluate((f[0],f[1:]),a))
                                 for a in range(1<<h))
                             for f in product(range(1<<d),repeat=h+1))
                formula,_=discover(plan,linear_support(plan),h,0)
                assert (formula is not None)==possible
                if possible:
                    assert all(valid[a] & (1<<evaluate(formula,a)) for a in range(1<<h))
                counts[str(possible)]+=1
    plan=family(3,True)
    formula,_=discover(plan,linear_support(plan),3,0)
    assert formula is None
    for a in range(8):
        rr,linear=probe_form(plan,linear_support(plan),a)
        assert qgap(rr,linear,0)==0
    quadratic,_=discover(plan,linear_support(plan),3,0,2)
    assert quadratic is not None
    for a in range(8):
        rr,linear=probe_form(plan,linear_support(plan),a)
        assert reverses_sign(rr,linear,evaluate(quadratic,a,2,3))
    qchecks=0
    for h in (1,2,3):
        d=1 if h==3 else 2
        terms=[m for m in range(1<<(d+h)) if m.bit_count()<=3]
        for _ in range(30):
            phase=[m for m in terms if rng.randrange(4)==0]
            plan=compile_stream(phase,d+h,[1<<i for i in range(d)])
            valid,_=oracle(phase,plan)
            ncoeff=1+h+comb(h,2)
            possible=any(all(valid[a] & (1<<evaluate((f[0],f[1:]),a,2,h))
                             for a in range(1<<h))
                         for f in product(range(1<<d),repeat=ncoeff))
            result,_=discover(plan,linear_support(plan),h,0,2)
            assert possible==(result is not None)
            qchecks+=1
    print('PASS',dict(counts),'exhaustive affine decisions,',qchecks,
          'exhaustive quadratic decisions, and planted all-zero nonlinear control')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tests',action='store_true')
    p.add_argument('--scaling',action='store_true')
    p.add_argument('--target-scale',action='store_true')
    p.add_argument('--degree',type=int,choices=(1,2),default=1)
    p.add_argument('--seeds',type=int,nargs='+',default=[280914,1613,912])
    args=p.parse_args()
    if args.tests:
        tests()
    elif args.scaling:
        scaling()
    elif args.target_scale:
        target_scale()
    else:
        for seed in args.seeds:
            case(seed,args.degree)
