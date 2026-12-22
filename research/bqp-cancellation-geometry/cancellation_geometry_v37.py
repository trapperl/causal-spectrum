"""Check and time three equivalent min-fill planners on the same exact solves."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from random import Random
from statistics import median
from time import perf_counter

from bqp_experiment_v5 import BudgetExceeded, bitlist
from bqp_modular_experiment import elimination_order as reference
from cancellation_geometry_v28_cases import HELDOUT_OFFSET, circuit_cases
from cancellation_geometry_v34 import integer_gap
from cancellation_geometry_v37_planner import bitset_rescan, elimination_order

PLANNERS = {'original': reference, 'bits': bitset_rescan, 'incremental': elimination_order}


def outcome(planner, phase, mask, cap):
    try:
        return planner(phase, mask, max_width=cap)
    except BudgetExceeded as exc:
        return str(exc)


def tests():
    cases = 0
    for n in range(7):
        mask = (1<<n)-1
        edges = [a|b for a,b in combinations(bitlist(mask),2)]
        for code in range(1<<len(edges)):
            phase = [e for i,e in enumerate(edges) if code & (1<<i)]
            truth = reference(phase,mask)
            assert bitset_rescan(phase,mask) == elimination_order(phase,mask) == truth
            cases += 1
    rng = Random(37001)
    for _ in range(300):
        vertices = [1<<i for i in rng.sample(range(150),rng.randrange(1,25))]
        mask = sum(vertices)
        phase = {sum(rng.sample(vertices,rng.randrange(min(len(vertices),6)+1)))
                 for _ in range(rng.randrange(80))}
        for cap in (rng.randrange(10), 150):
            truth = outcome(reference,phase,mask,cap)
            assert outcome(bitset_rescan,phase,mask,cap) == truth
            assert outcome(elimination_order,phase,mask,cap) == truth
    # A four-cycle: eliminating bit 1 changes the score of non-neighbor 2.
    stats = Counter()
    assert elimination_order([5,9,6,10],15,stats=stats) == ([1,2,4,8],3)
    assert stats['outside_updates'] == 1
    print(f'PASS {cases} exhaustive labeled graphs; 600 sparse-label/cap comparisons; four-cycle tie regression.')


def bench(repeats):
    for offset in (0,HELDOUT_OFFSET,340000,350000,360000,370000):
        for seed,phase,mask,truth in circuit_cases(bool(offset),offset=offset):
            try:
                expected = reference(phase,mask,max_width=17)
            except BudgetExceeded as e:
                assert all(outcome(p,phase,mask,17) == str(e) for p in PLANNERS.values())
                print(json.dumps(dict(seed=seed,offset=offset,skipped=str(e))),flush=True)
                continue
            stats = Counter()
            assert elimination_order(phase,mask,max_width=17,stats=stats) == expected
            n = mask.bit_count()
            stats['rescan_full_scores'] = n*(n+1)//2
            planning, total = defaultdict(list), defaultdict(list)
            methods = list(PLANNERS)
            for rep in range(repeats):
                seq = methods[rep%3:]+methods[:rep%3]
                for method in seq:
                    start = perf_counter()
                    order,width = PLANNERS[method](phase,mask,max_width=17)
                    planned = perf_counter()
                    answer,_ = integer_gap(phase,order,pinning='immediate',pair_width=6)
                    elapsed = perf_counter()-start
                    assert (order,width)==expected and answer==truth
                    planning[method].append(planned-start)
                    total[method].append(elapsed)
            print(json.dumps(dict(seed=seed,offset=offset,n=n,width=width,order=order,gap=truth,
                                  stats=dict(stats),plan_s={k:median(v) for k,v in planning.items()},
                                  total_s={k:median(v) for k,v in total.items()},
                                  plan_samples=planning,total_samples=total)),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tests',action='store_true')
    parser.add_argument('--repeats',type=int,default=9)
    args = parser.parse_args()
    if args.repeats<1:
        parser.error('positive repeats required')
    if args.tests:
        tests()
    else:
        bench(args.repeats)
