"""Independent small gate checks, complementary parameter families, and boundary checks."""
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
import json
from random import Random

from bqp_experiment_v5 import reference, substitute
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import layout, monomial_oracle
from cancellation_geometry_v59 import discover, solve, solve_phases


def gates(n,f,g,shift,offset=False):
    return layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),shift,offset)


def emit(**row):
    print(json.dumps(row,default=str),flush=True)


def checks():
    rng=Random(59001)
    hist=Counter()
    for n in range(2,8):
        terms=[sum(1<<i for i in group) for degree in range(4)
               for group in combinations(range(n),degree)]
        for trial in range(24):
            f,g=({t for t in terms if rng.random()<.23} for _ in range(2))
            shift=rng.sample(range(n),rng.randint(1,n))
            circuit,out=gates(n,f,g,shift,bool(trial%2))
            result=solve(circuit,out)
            assert result.probability==reference(circuit,out)[0]
            hist[str(result.d)]+=1
    assert solve_phases({7},{7},3,0).probability==0
    assert solve_phases({7},{7},3,0,True).probability==1
    try:
        solve_phases({15},set(),4,1)
    except Unsupported:
        pass
    else:
        raise AssertionError('quartic accepted')
    emit(kind='small_gate_checks',cases=sum(hist.values()),d_histogram=hist)


def many_selectors(m):
    l=3*m
    n=2*l
    pair={ (1<<i)|(1<<(l+i)) for i in range(l) }
    f=pair|{7<<(l+3*i) for i in range(m)}
    dual=pair|{7<<(3*i) for i in range(m)}
    rng=Random(59010+m)
    for _ in range(3*n):
        i,j=rng.sample(range(n),2)
        a,b=1<<i,1<<j
        f=substitute(f,a,{a,b})
        dual=substitute(dual,b,{a,b})
    for flip in (False,True):
        g=dual ^ {7} ^ ({1} if flip else set())
        circuit,out=gates(n,f,g,[0])
        result=solve(circuit,out,max_d=0)
        assert result.d==0 and result.probability==Fraction(3 if flip else 1,4)
        if n<=12:
            assert result.probability==reference(circuit,out)[0]
        emit(kind='scrambled_pairing',blocks=m,wires=n,gates=len(circuit),
             **asdict(result))


def large_d(m):
    n=2*m+1
    f={1|(1<<(1+2*i))|(1<<(2+2*i)) for i in range(m)}
    for flip in (False,True):
        g=f ^ ({1} if flip else set())
        chart=discover(f,derivative(g,1),n,1)
        assert chart.d==2*m
        p=Fraction((1<<m)+1,4<<m)
        if flip:
            p=1-p
        checked=False
        if m<=4:
            circuit,out=gates(n,f,g,[0])
            assert solve(circuit,out).probability==reference(circuit,out)[0]==p
            checked=True
        try:
            solve_phases(f,g,n,1,max_d=chart.d-1)
        except Unsupported:
            pass
        else:
            raise AssertionError('budget was ignored')
        emit(kind='large_d',wires=n,d=chart.d,quadratic_sums_required=1<<chart.d,
             analytic_probability=p,statevector_checked=checked)


if __name__=='__main__':
    checks()
    for m in (1,2,4,8):
        many_selectors(m)
    for m in (2,3,4,12,48):
        large_d(m)
