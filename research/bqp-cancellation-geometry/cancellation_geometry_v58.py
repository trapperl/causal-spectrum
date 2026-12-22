"""R58. Bound a remaining cell partway through integer bucket elimination.

Run OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v58.py.
The comparison begins with the other three cells known. The target is last in
the existing fixed order. Replay applies the same rule to cell 3 of every
Round 57 cubic case that would still need its positive-cost contraction.
"""
from dataclasses import dataclass
from fractions import Fraction
from random import Random
from statistics import median
from time import perf_counter
import json

import numpy as np
from bqp_experiment_v5 import BudgetExceeded, bitlist
from bqp_modular_experiment import elimination_order
from cancellation_geometry_v9 import gap
from cancellation_geometry_v57 import (chosen_directions, circuit, core, interval,
    prepare_cell, reduce_circuit, restriction_pair, solve_cell, verdict)

WIDTH = 12
CHECK_AT = 12


@dataclass
class Factor:
    scope: int
    data: object
    sign_only: bool = False
    norms: object = None


def envelope(factors,live,scalar):
    """Use sum norms on disjoint scopes and max norms on the other scopes."""
    records = []
    inspected = 0
    for f in factors:
        if f.sign_only:
            continue
        if f.norms is None:
            absolute = np.abs(f.data)
            f.norms = int(absolute.max()), int(absolute.sum())
            inspected += absolute.size
        maximum, mass = f.norms
        if not maximum:
            return 0,inspected
        ratio = Fraction(mass,maximum*f.data.size)
        records.append((ratio,f.scope,maximum,mass))
    occupied = 0
    bound = abs(scalar)
    for ratio,scope,maximum,mass in sorted(records):
        if ratio < 1 and not scope & occupied:
            bound *= mass
            occupied |= scope
        else:
            bound *= maximum
    return bound << (live ^ occupied).bit_count(), inspected


def eliminate(poly,live,order,scale,stop):
    factors = []
    scalar = -1 if 0 in poly else 1
    unary = 0
    for term in sorted(poly-{0}):
        if term.bit_count()==1:
            unary |= term
        else:
            data = np.ones((2,)*term.bit_count(),dtype=object)
            data.flat[-1] = -1
            factors.append(Factor(term,data,True))
    products = scans = checks = 0
    for x in order:
        if stop and live.bit_count()<=CHECK_AT:
            radius,visited = envelope(factors,live,scalar)
            scans += visited
            checks += 1
            if stop(abs(scale)*radius):
                return dict(exact=False,radius=abs(scale)*radius,products=products,
                            scans=scans,checks=checks,left=live.bit_count())
        touching = [f for f in factors if x & f.scope]
        factors = [f for f in factors if not x & f.scope]
        live ^= x
        if not touching:
            scalar *= 0 if unary & x else 2
        else:
            scope = 0
            for f in touching:
                scope |= f.scope
            axes = tuple(bitlist(scope))
            prod = 1
            for f in sorted(touching,key=lambda f:f.scope.bit_count()):
                prod = prod * f.data.reshape(tuple(2 if y&f.scope else 1 for y in axes))
            products += prod.size
            a,b = np.moveaxis(prod,axes.index(x),0)
            value = np.asarray(a-b if unary & x else a+b,dtype=object)
            if scope==x:
                scalar *= int(value)
            else:
                factors.append(Factor(scope^x,value))
        if not scalar:
            break
    signed = scalar*scale
    return dict(exact=True,signed=signed,radius=abs(signed),products=products,
                scans=scans,checks=checks,left=0)


def controls():
    rng=Random(5801)
    for n in range(3,9):
        v=(1<<n)-1
        for _ in range(16):
            f={m for m in range(1<<n) if m.bit_count()<=3 and rng.random()<.13}
            truth=gap(f,v)
            def verify(radius):
                assert abs(truth)<=radius
                return False
            order,_=elimination_order(f,v,WIDTH)
            assert eliminate(f,v,order,1,verify)['signed']==truth


def measure(h,w,known,den,method):
    start=perf_counter()
    if method=='old':
        value,work=solve_cell(prepare_cell(h,w))
        row=dict(exact=True,signed=value,radius=abs(value),products=work,scans=0)
    else:
        h,w,scale=core(h,w)
        order,width=elimination_order(h,w,WIDTH)
        def enough(radius):
            return verdict(*interval(known,radius,den)) in ('YES','NO')
        row=eliminate(h,w,order,scale,enough if method=='bound' else None)
        row['width']=width
    row['seconds']=perf_counter()-start
    return row


def run_case(record):
    _,(f,v,den)=reduce_circuit(circuit(record['data_wires'],record['seed']))
    cells=list(restriction_pair(f,v,*chosen_directions(f,v,2)))
    start=perf_counter()
    known=sum(solve_cell(prepare_cell(h,w))[0] for h,w in cells[:3])
    prefix_seconds=perf_counter()-start
    h,w=cells[3]
    methods=('old','exact','bound')
    runs={m:[] for m in methods}
    try:
        for rep in range(9):
            shift=rep%3
            for m in methods[shift:]+methods[:shift]:
                runs[m].append(measure(h,w,known,den,m))
    except BudgetExceeded:
        return dict(seed=record['seed'],status='over width cap')
    rows={}
    for m,results in runs.items():
        row=results[0].copy()
        row['seconds']=median(r['seconds'] for r in results)
        rows[m]=row
    value=rows['old']['signed']
    assert rows['exact']['signed']==value
    truth=(1-Fraction(known+value,den))/2
    assert truth==Fraction(record['p'])
    bounded=rows['bound']
    assert abs(value)<=bounded['radius']
    bounds=[truth,truth] if bounded['exact'] else interval(known,bounded['radius'],den)
    assert bounds[0]<=truth<=bounds[1] and verdict(*bounds)==record['side']
    return dict(seed=record['seed'],panel=record['panel'],status='verified',
                prefix_seconds=prefix_seconds,truth=truth,known=known,den=den,
                interval=bounds,routes=rows)


if __name__=='__main__':
    controls()
    with open('cancellation_geometry_v57_results.jsonl') as stream:
        for record in map(json.loads,stream):
            if (record.get('stage')=='four cells' and record['fixed'].get('cells')==4
                    and record['cell_entries'][3]>0):
                print(json.dumps(run_case(record),default=str),flush=True)
