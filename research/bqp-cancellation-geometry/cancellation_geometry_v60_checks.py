"""Reproduce the coupled family, statevector checks and parameter checks."""
from collections import Counter
from dataclasses import asdict
from fractions import Fraction
from itertools import combinations
from random import Random
import json

from bqp_experiment_v5 import bitlist, reference, substitute
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v47 import minimum_cuts
from cancellation_geometry_v51 import center_blocks
from cancellation_geometry_v59 import discover, solve as old_solve
from cancellation_geometry_v59_checks import gates
from cancellation_geometry_v60 import solve, solve_phases


def emit(**row):
    print(json.dumps(row,default=str),flush=True)


def family(ell,swap=False,remove_correlation=False):
    if ell<=0 or ell%2:
        raise ValueError('ell must be positive and even')
    m=1+ell
    n=1+2*m
    a=[1<<(1+i) for i in range(m)]
    b=[1<<(1+m+i) for i in range(m)]
    q={x|y for x,y in zip(a,b)}
    coupling=set()
    correlation=set()
    weight={a[0]}
    for i in range(1,m,2):
        coupling.update((a[i]|b[i+1],a[i+1]|b[i],a[i+1]|b[i+1]))
        correlation.update((a[0]|a[i]|a[i+1],a[0]|a[i+1]))
        weight.add(b[i]|b[i+1])
    triples={a[i]|a[i+1]|a[i+2] for i in range(1,m-2,3)}
    first={1|term for term in q} ^ coupling ^ triples
    if not remove_correlation:
        first ^= correlation
    if swap:
        first ^= q
    return n,first,{1|term for term in weight}


def scramble(n,f,g):
    # Dual shears preserve the single physical output shift e_0.
    rng=Random(60000+n)
    for _ in range(3*n):
        i=rng.randrange(1,n)
        j=rng.choice([j for j in range(n) if j!=i])
        a,b=1<<i,1<<j
        f=substitute(f,a,{a,b})
        g=substitute(g,b,{a,b})
    return f,g


def family_case(ell,swap,scrambled=False,remove_correlation=False):
    n,f,g=family(ell,swap,remove_correlation)
    if scrambled:
        f,g=scramble(n,f,g)
    raw,out=gates(n,f,g,[0])
    ans=solve(raw,out,max_d=0)
    bias=Fraction(1,1<<(ell//2)) if remove_correlation else 1
    p=(1-(1 if not swap else -1)*Fraction(bias,2))/2
    assert ans.probability==p
    assert ans.quadratic_sums==1
    assert ans.branch_dimensions==((None,0) if swap else (0,None))
    chart=discover(f,derivative(g,1),n,1)
    assert chart is not None and chart.d==ell
    if n<=15:
        assert reference(raw,out)[0]==p
    if ell<=4:
        assert old_solve(raw,out).probability==p
    verified_blocks=None
    verified_cuts=None
    if ell<=6 and not remove_correlation:
        parts,_=center_blocks(f,n)
        verified_blocks=list(map(len,parts))
        assert verified_blocks==[n]
    if ell<=4 and not remove_correlation:
        cuts=minimum_cuts(f,n,ell//3+2)
        assert cuts is not None and len(cuts)>=ell//3
        verified_cuts=len(cuts)
    emit(kind='family',wires=n,ell=ell,swap=swap,scrambled=scrambled,
         removed_correlation=remove_correlation,old_d=chart.d,
         selector_lower_bound=ell//3,computed_minimum_selectors=verified_cuts,
         computed_cubic_block_sizes=verified_blocks,statevector_checked=n<=15,
         **asdict(ans))


def split_limit(m,swap):
    n=2*m+1
    q={(1<<(1+i))|(1<<(1+m+i)) for i in range(m)}
    selector={1|term for term in q}
    r={7<<(1+i) for i in range(0,m,3)}
    f=selector ^ r ^ (q if swap else set())
    raw,out=gates(n,f,selector,[0])
    inner=discover({t>>1 for t in r},{t>>1 for t in q},2*m,0)
    assert inner.d==m
    assert discover(f,derivative(selector,1),n,1).d==2*m
    p=Fraction((1<<m)+1,4<<m)
    if swap:
        p=1-p
    if m<=6:
        result=solve(raw,out)
        assert result.probability==reference(raw,out)[0]==p
        assert result.branch_dimensions==((0,m) if swap else (m,0))
    try:
        solve(raw,out,max_d=0)
    except Unsupported:
        pass
    else:
        raise AssertionError('expected a positive split dimension')
    emit(kind='split_limit',wires=n,swap=swap,selector_lower_bound=m//3,
         old_d=2*m,large_branch_dimension=m,analytic_probability=p,
         exact_and_statevector_checked=m<=6)


def controls():
    rng=Random(60001)
    labels=Counter()
    for n in range(1,8):
        terms=[sum(1<<i for i in group) for d in range(4)
               for group in combinations(range(n),d)]
        for trial in range(24):
            f,g=({t for t in terms if rng.random()<.26} for _ in range(2))
            shift=rng.randrange(1,1<<n)
            circuit,out=gates(n,f,g,[b.bit_length()-1 for b in bitlist(shift)],trial%2)
            ans=solve(circuit,out)
            assert ans.probability==reference(circuit,out)[0]
            s=ans.probability
            labels['NO' if s<=Fraction(1,3) else 'YES' if s>=Fraction(2,3) else 'gap']+=1
    for flip in (True,False):
        assert solve_phases({7},set(),3,0,flip).probability==int(flip)
    emit(kind='random_gate_checks',counts=labels,total=sum(labels.values()))


if __name__=='__main__':
    controls()
    for ell in (2,4,6,12,24,48):
        for swap in (False,True):
            family_case(ell,swap)
    for swap in (False,True):
        family_case(6,swap,scrambled=True)
        family_case(6,swap,remove_correlation=True)
    for m in (3,6,24):
        for swap in (False,True):
            split_limit(m,swap)
