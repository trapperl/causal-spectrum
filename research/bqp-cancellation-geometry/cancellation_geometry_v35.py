"""Test pre-join forced-bit substitution against Round 34."""
import argparse
from collections import Counter, defaultdict
import json
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
from bqp_experiment_v5 import BudgetExceeded, bitlist
from bqp_modular_experiment import elimination_order
from cancellation_geometry_v28_cases import HELDOUT_OFFSET, circuit_cases
from cancellation_geometry_v34 import integer_gap


class Audit:
    """Predict signed-axis removals before Round 34 builds the original bucket."""
    def __init__(self):
        self.counts = Counter()

    def start(self, x, touched):
        self.predicted = {}
        pin = next((int(table[0] == 0) for qs,table,_ in touched
                    if len(qs)==1 and (table[0]==0) != (table[1]==0)), None)
        if pin is None:
            return
        sliced = []
        for qs,table,_ in touched:
            i = qs.index(x)
            sliced.append((qs[:i]+qs[i+1:], np.moveaxis(table,i,0)[pin]))
        for y in {b for q,_ in sliced for b in q}:
            sign = 1
            for q,a in sliced:
                if y not in q:
                    continue
                left,right = np.moveaxis(a,q.index(y),0)
                if np.array_equal(left,right):
                    continue
                if np.array_equal(left,-right):
                    sign *= -1
                else:
                    break
            else:
                self.predicted[y] = sign
                self.counts['predictions'] += 1

    def removed(self, y, equal):
        self.counts['removed'] += 1
        if y in self.predicted:
            assert self.predicted[y] == (1 if equal else -1)
            self.counts['matched_equal' if equal else 'matched_opposite'] += 1


def tests():
    rng = Random(35001)
    totals = Counter()
    for n in range(9):
        terms = [m for m in range(1<<n) if m.bit_count()<=3]
        for _ in range(40):
            phase = {m for m in terms if rng.randrange(5)==0}
            order = list(bitlist((1<<n)-1))
            rng.shuffle(order)
            truth = sum((-1)**(sum(x&m==m for m in phase)%2) for x in range(1<<n))
            for mode in ('scheduled','immediate'):
                value,stats = integer_gap(phase,order,pinning=mode)
                assert value == truth
                totals['comparisons'] += 1
                totals['forced_steps'] += stats['forced_steps']
    for forced in (0,1):
        # Summing t in t(x+forced) fixes x even when its scheduled turn is last.
        t,x,y,z = (1,2,4,8)
        phase = {t|x,x|y,y|z,x}
        if forced:
            phase.add(t)
        for mode in ('scheduled','immediate'):
            order = [t,y,z,x]
            truth = sum((-1)**(sum(a&m==m for m in phase)%2) for a in range(16))
            answer, stats = integer_gap(phase,order,pinning=mode)
            assert answer == truth and stats['forced_steps'] > 0
    order = [1<<i for i in range(1,81)] + [1]
    for mode in ('scheduled','immediate'):
        assert integer_gap({0} | {1|x for x in order[:-1]},order,pinning=mode)[0] == -(1<<80)
    print(dict(totals), 'plus four planted pin checks and two large signed checks')


def star_control():
    """Stress an intentionally wide fixed order. Greedy order avoids this star."""
    for neighbors in (6, 12, 18):
        t, x = 1, 2
        leaves = [1<<i for i in range(2,neighbors+2)]
        phase = {t|x} | {x|y for y in leaves}
        order = [t,x,*leaves]
        row = {}
        for name,mode in [('plain',None),('forced','immediate')]:
            answer,stats = integer_gap(phase,order,pinning=mode)
            assert answer == 1 << (neighbors+1)
            row[name] = stats['product_entries']
        print(json.dumps(dict(neighbors=neighbors, **row)))

def run(offsets, repeats):
    for offset in offsets:
        for seed,phase,mask,truth in circuit_cases(bool(offset),offset=offset):
            try:
                order,width = elimination_order(phase,mask,max_width=17)
            except BudgetExceeded:
                print(json.dumps(dict(seed=seed,skipped='width exceeds 17')),flush=True)
                continue
            audit = Audit()
            assert integer_gap(phase,order,compress=True,audit=audit)[0] == truth
            times = defaultdict(list)
            counts = {}
            for rep in range(repeats):
                start = perf_counter()
                order,_ = elimination_order(phase,mask,max_width=17)
                setup = perf_counter()-start
                methods = ['plain','scheduled','immediate','postscan']
                for m in methods[rep%4:]+methods[:rep%4]:
                    start = perf_counter()
                    value, stats = integer_gap(phase,order,compress=m=='postscan',
                                               pinning=m if m in ('scheduled','immediate') else None)
                    elapsed = perf_counter()-start
                    assert value == truth
                    counts[m] = dict(stats)
                    times[m].append(setup+elapsed)
            print(json.dumps(dict(seed=seed,width=width,gap=truth,audit=dict(audit.counts),
                                  median_s={m:median(t) for m,t in times.items()},
                                  samples=times,stats=counts)),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tests',action='store_true')
    p.add_argument('--control',action='store_true')
    p.add_argument('--offsets',nargs='+',type=int,default=[0,HELDOUT_OFFSET,340000,350000])
    p.add_argument('--repeats',type=int,default=8)
    args = p.parse_args()
    if args.repeats<1:
        p.error('positive repeats required')
    if args.tests:
        tests()
    elif args.control:
        star_control()
    else:
        run(args.offsets,args.repeats)
