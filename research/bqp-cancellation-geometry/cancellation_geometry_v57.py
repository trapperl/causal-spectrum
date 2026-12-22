"""R57. Freeze bound removed per forecast entry and compare all 24 orders offline.

Run OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v57.py after Round 56.
"""
from collections import Counter
from fractions import Fraction
from itertools import permutations
import json
from statistics import median
from time import perf_counter

from cancellation_geometry_v56_cells import (
    HIGH, LIMIT, LOW, bitlist, checkpoint, chosen_directions, circuit, compact, contract,
    core, degree_bound, make_plan, ordered_tree, quadratic_gap, reference,
    restriction_pair, search, verdict,
)


def reduce_circuit(gates):
    f,v,den = checkpoint(gates,0)
    order = list(bitlist(v))
    root,_ = ordered_tree(f,order)
    f,v,exponent,*_ = search(f,v,order,steps=2,initial=root)
    f,v,scale = core(f,v)
    den /= Fraction(2)**exponent
    if not scale or not any(m.bit_count()==3 for m in f):
        p = (1-Fraction(scale*quadratic_gap(f,v) if scale else 0,den))/2
        return p,None
    return None,(compact(f,v),(1<<v.bit_count())-1,den/scale)


def prepare_cell(h,w):
    h,w,scale = core(h,w)
    plan = make_plan(h,w,8) if scale and any(t.bit_count()==3 for t in h) else None
    return h,w,scale,plan


def solve_cell(prepared):
    h,w,scale,plan = prepared
    if plan is None:
        return (scale*quadratic_gap(h,w) if scale else 0),0
    value,_,work = contract(h,plan)
    return scale*value,work


def interval(known,radius,den):
    a,b=sorted((1-Fraction(known+s*radius,den))/2 for s in (-1,1))
    return max(0,a), min(1,b)


def route(residual, ranked, audit=False):
    start=perf_counter()
    f,v,den=residual
    cells=list(restriction_pair(f,v,*chosen_directions(f,v,2)))
    bounds=[degree_bound(h,w) for h,w in cells]
    prepared={}
    order=list(range(4))
    if ranked:
        for i,cell in enumerate(cells):
            prepared[i]=prepare_cell(*cell)
        def priority(i):
            plan=prepared[i][-1]
            return -Fraction(bounds[i],1+(plan.entries if plan else 0)),i
        order.sort(key=priority)
    setup=perf_counter()-start
    known=work=charged=0
    radius=sum(bounds)
    values={}
    for step in range(5):
        low,high=interval(known,radius,den)
        label=verdict(low,high)
        if (label and not audit) or step==4:
            return dict(order=order,cells=step,entries=work,interval=[low,high],label=label,
                        seconds=perf_counter()-start,setup_seconds=setup),values,bounds
        i=order[step]
        job=prepared[i] if i in prepared else prepare_cell(*cells[i])
        if job[-1]:
            charged+=job[-1].entries
            if charged>LIMIT:
                return dict(status='over budget',cells=step,entries=work),None,bounds
        val,count=solve_cell(job)
        assert abs(val)<=bounds[i]
        values[i]=val,count
        known+=val
        radius-=bounds[i]
        work+=count


def oracle(values,bounds,den):
    # Hindsight only. All routes use the same stopping certificate.
    choices=[]
    for order in permutations(range(4)):
        known=work=0
        radius=sum(bounds)
        for step in range(5):
            if verdict(*interval(known,radius,den)):
                choices.append((work,step,order))
                break
            i=order[step]
            value,count=values[i]
            known+=value
            radius-=bounds[i]
            work+=count
    work,step,order=min(choices)
    return dict(entries=work,cells=step,order=order)


def case(n,seed,gates,truth,panel):
    start=perf_counter()
    p,residual=reduce_circuit(gates)
    row=dict(kind='case',panel=panel,data_wires=n,seed=seed,p=truth,
             side=verdict(truth,truth),common_seconds=perf_counter()-start)
    if residual is None:
        assert p==truth
        return dict(**row,stage='exact in preprocessing')
    logs={False:[],True:[]}
    for rep in range(6):
        for ranked in ((False,True) if rep%2==0 else (True,False)):
            ticket,_,_=route(residual,ranked)
            logs[ranked].append(ticket)
    for ranked,runs in logs.items():
        summary=runs[0].copy()
        for key in summary:
            if key in ('seconds','setup_seconds'):
                summary[key]=median(r[key] for r in runs)
            else:
                assert all(r[key]==summary[key] for r in runs)
        if 'interval' in summary:
            a,b=summary['interval']
            assert a<=truth<=b and summary['label']==row['side']
        row['ranked' if ranked else 'fixed']=summary
    exact,values,bounds=route(residual,False,audit=True)
    if values is not None:
        assert tuple(exact['interval'])==(truth,truth)
        row.update(full_entries=exact['entries'],oracle=oracle(values,bounds,residual[2]),
                   cell_entries=[values[i][1] for i in range(4)])
        for method in ('fixed','ranked'):
            if 'label' in row[method]:
                assert row['oracle']['entries']<=row[method]['entries']<=exact['entries']
    return dict(**row,stage='four cells')


def emit(row):
    print(json.dumps(row,default=str),flush=True)


if __name__=='__main__':
    with open('cancellation_geometry_v56_cells_results.jsonl') as stream:
        for r in map(json.loads,stream):
            if r['kind']=='case':
                n,seed=r['data_wires'],r['seed']
                emit(case(n,seed,circuit(n,seed),Fraction(r['reference']),'replay'))
    for n in (8,10,12):
        screened,selected=Counter(),Counter()
        for i in range(500):
            seed=760000+n*1000+i
            gates=circuit(n,seed)
            truth,_=reference(gates,0)
            side='YES' if truth>=HIGH else 'NO' if truth<=LOW else 'gap'
            screened[side]+=1
            if side=='gap' or selected[side]==3:
                continue
            selected[side]+=1
            emit(case(n,seed,gates,truth,'fresh'))
            if selected['YES']==selected['NO']==3:
                break
        emit(dict(kind='sampling',data_wires=n,screened=screened,selected=selected))
