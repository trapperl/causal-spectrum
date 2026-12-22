"""R56 follow-up: test the promise after each of four signed cell contributions.

Run after cancellation_geometry_v56.py in the same directory. Also evaluates
a fixed fresh validation stream, first two cases of each side at each size.
"""
import json
from collections import Counter
from fractions import Fraction
from random import Random
from time import perf_counter

from cancellation_geometry_v16 import chosen_directions, degree_bound
from cancellation_geometry_v22 import restriction_pair
from cancellation_geometry_v56 import (
    HIGH, LIMIT, LOW, bitlist, checkpoint, compact, contract, core, make_plan,
    ordered_tree, quadratic_gap, random_circuit, reference, search, verdict,
)


def solve_cells(gates):
    start = perf_counter()
    f,v,den = checkpoint(gates,0)
    order = list(bitlist(v))
    tree,_ = ordered_tree(f,order)
    f,v,exponent,*_ = search(f,v,order,steps=2,initial=tree)
    f,v,scale = core(f,v)
    den /= Fraction(2)**exponent
    if not scale or not any(m.bit_count()==3 for m in f):
        p = (1-Fraction(scale*quadratic_gap(f,v) if scale else 0,den))/2
        return dict(stage='exact in preprocessing', p=p, seconds=perf_counter()-start)
    den /= scale
    f = compact(f,v)
    v = (1 << v.bit_count())-1
    common = perf_counter()-start
    start = perf_counter()
    a,b = chosen_directions(f,v,2)
    cells = list(restriction_pair(f,v,a,b))
    bounds = [degree_bound(h,w) for h,w in cells]
    radius = sum(bounds)
    known = work = charged = 0
    first = None
    for done in range(5):
        low,high = sorted((1-Fraction(known + sign*radius,den))/2 for sign in (-1,1))
        interval = [max(0,low),min(1,high)]
        assert interval[0] <= interval[1]
        label = verdict(*interval)
        if label is not None and first is None:
            first = dict(label=label, interval=interval, cells=done, entries=work,
                         seconds=perf_counter()-start)
        if done == 4:
            break
        h,w = cells[done]
        h,w,mult = core(h,w)
        if mult and any(t.bit_count()==3 for t in h):
            plan = make_plan(h,w,8)
            if charged + plan.entries > LIMIT:
                break
            val,_,entries = contract(h,plan)
            work += entries
            charged += plan.entries
        else:
            val = quadratic_gap(h,w) if mult else 0
        contribution = mult*val
        assert abs(contribution)<=bounds[done]
        known += contribution
        radius -= bounds[done]
    elapsed = perf_counter()-start
    start = perf_counter()
    direct = make_plan(f,v,8)
    baseline = dict(bound=direct.entries)
    if direct.entries<=LIMIT:
        signed,_,entries = contract(f,direct)
        baseline.update(entries=entries,p=(1-Fraction(signed,den))/2)
    baseline['seconds'] = perf_counter()-start
    return dict(stage='cells',common_seconds=common,first=first,final_interval=interval,
                finished=(done==4),entries=work,seconds=elapsed,direct=baseline)


def circuit(n,seed):
    return [('H',k) for k in range(n)] + random_circuit(n,11*n,Random(seed))


def log_case(n,seed,gates,truth,panel):
    row = solve_cells(gates)
    if row['stage']=='cells':
        first = row['first']
        if first:
            assert first['interval'][0]<=truth<=first['interval'][1]
            assert first['label']==verdict(truth,truth)
        assert row['final_interval'][0]<=truth<=row['final_interval'][1]
        if 'p' in row['direct']:
            assert row['direct']['p']==truth
    else:
        assert row['p']==truth
    print(json.dumps(dict(kind='case',panel=panel,data_wires=n,seed=seed,reference=truth,
                          side=verdict(truth,truth),**row),default=str),flush=True)


if __name__=='__main__':
    with open('cancellation_geometry_v56_results.jsonl') as stream:
        for row in map(json.loads,stream):
            if row['kind']=='case':
                n,seed=row['data_wires'],row['seed']
                log_case(n,seed,circuit(n,seed),Fraction(row['reference']),'original')
    for n in (8,10,12):
        selected,screened=Counter(),Counter()
        for i in range(400):
            seed=660000+n*1000+i
            gates=circuit(n,seed)
            truth,_=reference(gates,0)
            side='YES' if truth>=HIGH else 'NO' if truth<=LOW else 'gap'
            screened[side]+=1
            if side=='gap' or selected[side]==2:
                continue
            selected[side]+=1
            log_case(n,seed,gates,truth,'validation')
            if selected['YES']==selected['NO']==2:
                break
        print(json.dumps(dict(kind='sampling',panel='validation',data_wires=n,
                              selected=selected,screened=screened)),flush=True)
