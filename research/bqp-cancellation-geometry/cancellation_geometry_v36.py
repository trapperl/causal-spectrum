"""Time exact equality substitution with the same order and reference gaps as Round 35."""
import argparse
import json
from collections import Counter, defaultdict
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
from bqp_experiment_v5 import BudgetExceeded, bitlist
from bqp_modular_experiment import elimination_order
from cancellation_geometry_v28_cases import HELDOUT_OFFSET, circuit_cases
from cancellation_geometry_v34 import integer_gap
from cancellation_geometry_v36_pairs import find_pair


def tests():
    rng = Random(36003)
    for n in (2,3):
        qs = tuple(bitlist((1<<n)-1))
        rank = {b:i for i,b in enumerate(qs)}
        for mask in range(1<<(1<<n)):
            a = np.array([(mask>>i)&1 for i in range(1<<n)]).reshape((2,)*n)
            rel = find_pair(qs,a,rank)
            valid = []
            live = list(zip(*np.nonzero(a)))
            for i in range(n):
                for j in range(i+1,n):
                    if len({pt[i] for pt in live})==2:
                        vals = {pt[i]^pt[j] for pt in live}
                        if len(vals)==1:
                            valid.append((qs[i],qs[j],vals.pop()))
            assert (rel in valid) if valid else rel is None
    tests_run = 0
    exercised = Counter()
    for n in range(9):
        terms = [m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(40):
            phase = {m for m in terms if rng.randrange(5)==0}
            order = list(bitlist((1<<n)-1))
            rng.shuffle(order)
            truth = sum((-1)**(sum(x&m==m for m in phase)%2) for x in range(1<<n))
            for width in (2,6):
                ans,stats = integer_gap(phase,order,pinning='immediate',pair_width=width)
                assert ans==truth
                exercised.update(stats)
                tests_run += 1
    for flip in (0,1):
        for sx in (0,1):
            for sy in (0,1):
                t,x,y,u,v = 1,4,2,8,16
                phase = {t|x,t|y,x|u,y|u,x|y|v}
                phase |= {b for b,on in [(t,flip),(x,sx),(y,sy)] if on}
                truth = sum((-1)**(sum(a&m==m for m in phase)%2) for a in range(32))
                ans,stats = integer_gap(phase,[t,x,u,v,y],pinning='immediate',pair_width=6)
                assert ans==truth and stats['opposite_steps' if flip else 'equal_steps']>=1
    # The same substitution must preserve arbitrarily large signed scalars.
    for flip in (0,1):
        extra = [1<<i for i in range(3,83)]
        phase = {3,5,0} | ({1} if flip else set())
        ans,stats = integer_gap(phase,[1,2,4,*extra],pinning='immediate',pair_width=6)
        assert ans==-(1<<82) and stats['opposite_steps' if flip else 'equal_steps']==1
    print('PASS: 272 exhaustive support masks,',tests_run,'small signed sums,',
          '8 planted sign/substitution checks and 2 large signed checks.')
    print('Random comparisons exercised',exercised['equal_steps'],'equal and',
          exercised['opposite_steps'],'opposite substitutions.')


def control():
    for n in (6,12,18):
        t,x,y=1,2,4
        leaves=[1<<i for i in range(3,n+3)]
        order=[t,x,*leaves,y]
        for flip in (0,1):
            phase={t|x,t|y} | {x|v for v in leaves} | ({t} if flip else set())
            out={}
            for label,width in [('forced',0),('pair',2)]:
                ans,stats=integer_gap(phase,order,pinning='immediate',pair_width=width)
                assert ans==1<<(n+1)
                out[label]=stats['product_entries']
            print(json.dumps(dict(leaves=n,flip=flip,**out)))


def bench(repeats):
    for offset in (0,HELDOUT_OFFSET,340000,350000,360000):
        for seed,phase,mask,truth in circuit_cases(bool(offset),offset=offset):
            times=defaultdict(list)
            stats={}
            for rep in range(repeats):
                start=perf_counter()
                try:
                    order,width=elimination_order(phase,mask,max_width=17)
                except BudgetExceeded:
                    print(json.dumps(dict(seed=seed,skipped='width exceeds 17')),flush=True)
                    break
                setup=perf_counter()-start
                modes=['plain','forced','pair2','pair6']
                for mode in modes[rep%4:]+modes[:rep%4]:
                    start=perf_counter()
                    ans,counts=integer_gap(phase,order,pinning=None if mode=='plain' else 'immediate',
                                           pair_width={'pair2':2,'pair6':6}.get(mode,0))
                    elapsed=perf_counter()-start
                    assert ans==truth
                    times[mode].append(elapsed+setup)
                    stats[mode]=dict(counts)
            else:
                print(json.dumps(dict(seed=seed,offset=offset,width=width,gap=truth,stats=stats,
                                      times=times,median_s={k:median(v) for k,v in times.items()})),flush=True)


def profile(repeats):
    """Retime the fresh batch with setup and arithmetic recorded separately."""
    for seed,phase,mask,truth in circuit_cases(True,offset=360000):
        samples = defaultdict(list)
        for rep in range(repeats):
            start = perf_counter()
            try:
                order,_ = elimination_order(phase,mask,max_width=17)
            except BudgetExceeded:
                print(json.dumps(dict(seed=seed,skipped='width exceeds 17')),flush=True)
                break
            samples['order'].append(perf_counter()-start)
            widths = (0,6) if rep%2 == 0 else (6,0)
            for width in widths:
                start = perf_counter()
                answer,_ = integer_gap(phase,order,pinning='immediate',pair_width=width)
                samples['pair6' if width else 'forced'].append(perf_counter()-start)
                assert answer == truth
        else:
            print(json.dumps(dict(seed=seed,median_s={k:median(v) for k,v in samples.items()},
                                  samples=samples)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tests',action='store_true')
    p.add_argument('--control',action='store_true')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--repeats',type=int,default=8)
    args=p.parse_args()
    if args.repeats<1:
        p.error('positive repeats required')
    if args.tests:
        tests()
    elif args.control:
        control()
    elif args.profile:
        profile(args.repeats)
    else:
        bench(args.repeats)
