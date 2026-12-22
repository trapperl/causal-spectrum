"""R52. Shared-coordinate separators and value-dependent simplification on seed 1613.

Run with OPENBLAS_NUM_THREADS=1 python cancellation_geometry_v52.py.
SciPy/HiGHS is used only for the balanced coordinate-separator comparison.
"""
from fractions import Fraction
from itertools import product
import json
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from bqp_experiment_v5 import reference
from cancellation_geometry_v17 import compact, insert
from cancellation_geometry_v22 import hyperplane, multi_proposals
from cancellation_geometry_v28_cover import bits
from cancellation_geometry_v48 import archive, quadratic_gap
from cancellation_geometry_v50 import adjacency, contract, core, make_plan
from cancellation_geometry_v51 import recover


def balanced_separator(phase,n,target,min_side):
    """V=A disjoint-union B disjoint-union S. Optimize physical |S|.
    The target is the first target coordinates; keep all outside coordinates
    together on A and require min_side target bits on EACH side.
    """
    graph=adjacency(phase,(1<<n)-1)
    rr,cc,values,lo,hi=[],[],[],[],[]
    def row(indices,coeffs,lower,upper):
        j=len(lo)
        for i,c in zip(indices,coeffs):
            rr.append(j)
            cc.append(i)
            values.append(c)
        lo.append(lower)
        hi.append(upper)
    for i in range(n):
        row([i,i+n],[1,1],0 if i<target else 1,1)
        for b in bits(graph[1<<i]):
            row([i,n+b.bit_length()-1],[1,1],0,1)
    for i in range(target,n):
        row([i],[1],1,1)
    for side in (0,n):
        row(range(side,side+target),[1]*target,min_side,target)
    mat=coo_matrix((values,(rr,cc)),shape=(len(lo),2*n)).tocsr()
    result=milp(-np.ones(2*n),integrality=np.ones(2*n),bounds=Bounds(0,1),
                constraints=LinearConstraint(mat,lo,hi),options={'mip_rel_gap':0})
    if not result.success:
        raise ValueError(result.message)
    a,b=tuple(sum(1<<i for i in range(n) if result.x[j+i]>.5) for j in (0,n))
    full=(1<<n)-1
    main=(1<<target)-1
    sep=full^a^b
    assert not a&b and sep&~main==0 and (full^main)&~a==0
    assert min((a&main).bit_count(),(b&main).bit_count())>=min_side
    assert all(not (t&a and t&b) for t in phase)
    dual=n+float(result.mip_dual_bound)
    assert abs(dual-sep.bit_count())<1e-6
    return dict(a=a,b=b,separator=sep,size=sep.bit_count(),solver_lower=dual)


def bridges(phase,a,b):
    basis={}
    count=0
    for x in bits(a):
        row=sum(y for y in bits(b) if (x|y) in phase)
        count+=row.bit_count()
        insert(basis,row)
    return dict(quadratic_edges=count,gf2_rank=len(basis))


def assess(phase,live,cap):
    """Compare direct, exact radical reduction, and a further basis change.
    No contraction outcomes or known probabilities are used to score plans.
    """
    direct=make_plan(phase,live,cap)
    options=[(direct.entries,'direct',direct.leaves,phase,direct,1)]
    reduced,w,scale=core(phase,live)
    n=w.bit_count()
    if not scale or not any(t.bit_count()==3 for t in reduced):
        value=scale*quadratic_gap(reduced,w) if scale else 0
        return dict(entries=0,leaves=0,how='quadratic',core_bits=n,blocks=[],
                    direct_entries=direct.entries,core_entries=0),(None,None,value)
    reduced=compact(reduced,w)
    core_plan=make_plan(reduced,(1<<n)-1,cap)
    options.append((core_plan.entries,'core',core_plan.leaves,reduced,core_plan,scale))
    changed,plan,info=recover(reduced,n,cap)
    options.append((plan.entries,'new basis',plan.leaves,changed,plan,scale))
    entries,how,leaves,chosen,ticket,mult=min(options,key=lambda t:t[0])
    return dict(entries=entries,leaves=leaves,how=how,core_bits=n,blocks=info['block_sizes'],
                direct_entries=direct.entries,core_entries=core_plan.entries),(chosen,ticket,mult)


def brute_separator(phase,n,target,minimum):
    best=None
    for labels in product(range(3),repeat=target):
        if min(labels.count(0),labels.count(1))<minimum:
            continue
        left=((1<<n)-(1<<target)) | sum(1<<i for i,c in enumerate(labels) if c==0)
        right=sum(1<<i for i,c in enumerate(labels) if c==1)
        if all(not (m&left and m&right) for m in phase):
            width=labels.count(2)
            if best is None or width<best:
                best=width
    return best


def checks():
    for n in (5,6,7):
        # Triple overlaps and an edge into the attached outside register.
        f={7,28, (1<<(n-1))|1}
        for minimum in (1,2):
            result=brute_separator(f,n,n-1,minimum)
            if result is not None:
                assert balanced_separator(f,n,n-1,minimum)['size']==result


def run():
    for seed,f,v,den,gates,out in archive():
        if seed!=1613:
            continue
        f,v,scale=core(f,v)
        n=v.bit_count()
        f,base_plan,info=recover(compact(f,v),n)
        assert info['block_sizes']==[51,3]
        den/=scale
        v=(1<<n)-1
        main=(1<<51)-1
        cubic={m for m in f if m.bit_count()==3}
        separator_start=perf_counter()
        for name,terms in [('cubic',cubic),('full',f)]:
            s=balanced_separator(terms,n,51,17)
            s.update(bridges(f,s['a'],s['b']))
            print(json.dumps(dict(kind='balanced',scope=name,**s)),flush=True)
        separator_seconds=perf_counter()-separator_start
        start=perf_counter()
        proposals,_=multi_proposals({m for m in cubic if not m & ~main},51,top=16)
        masks=sorted(set(bits(main))|set(proposals),key=lambda x:(x.bit_count(),x))
        best=None
        for mask in masks:
            records=[]
            jobs=[]
            for h,w in hyperplane(f,v,mask):
                stats,job=assess(h,w,8)
                records.append(stats)
                jobs.append(job)
            total=sum(row['entries'] for row in records)
            print(json.dumps(dict(kind='candidate',mask=mask,branches=records,entries=total)),
                  flush=True)
            score=total,mask.bit_count(),mask
            if best is None or score<best[0]:
                best=score,records,jobs
        discovery_seconds=perf_counter()-start
        score,branches,jobs=best
        start=perf_counter()
        calculated=actual=leaves=0
        for phase,plan,scale in jobs:
            if plan is None:
                calculated+=scale
            else:
                value,count,work=contract(phase,plan)
                calculated+=scale*value
                actual+=work
                leaves+=count
        chosen_seconds=perf_counter()-start
        start=perf_counter()
        raw,count,base_work=contract(f,base_plan)
        baseline_seconds=perf_counter()-start
        p=(1-Fraction(calculated,den))/2
        assert raw==calculated and p==reference(gates,out)[0]
        print(json.dumps(dict(kind='verified',probability=str(p),num_candidates=len(masks),
                              best_mask=score[-1],entries_bound=score[0],entries_used=actual,
                              leaves=leaves,baseline_bound=base_plan.entries,
                              baseline_used=base_work,baseline_leaves=count,
                              search_seconds=round(discovery_seconds,3),
                              separators_seconds=round(separator_seconds,3),
                              chosen_contract_seconds=round(chosen_seconds,3),
                              baseline_contract_seconds=round(baseline_seconds,3))),flush=True)


if __name__=='__main__':
    checks()
    run()
