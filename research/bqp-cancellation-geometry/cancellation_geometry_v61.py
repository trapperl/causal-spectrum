"""Exact affine Walsh support, parity marginals and a support-aware R60 solver."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import binary_kernel, bitlist, substitute
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v18 import walsh
from cancellation_geometry_v21 import radical
from cancellation_geometry_v24 import value
from cancellation_geometry_v25 import essential
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v51 import apply
from cancellation_geometry_v59 import discover, signed_overlap
from cancellation_geometry_v60 import readout_branches


def check_phase(phase,n,degree):
    if n<0 or any(t<0 or t.bit_length()>n or t.bit_count()>degree for t in phase):
        raise Unsupported(f'expected degree at most {degree} on {n} bits')


def support_equations(phase,n):
    """Independent RREF equations for the affine hull of all nonzero Walsh bins."""
    check_phase(phase,n,3)
    live=(1<<n)-1
    directions=radical(phase,live)
    linear_rows=defaultdict(int)
    for i,a in enumerate(directions):
        for term in derivative(phase,a):
            if term:
                linear_rows[term] |= 1<<i
    equations=[]
    for coeff in binary_kernel(linear_rows.values(),(1<<len(directions))-1):
        a=apply(directions,coeff)
        # Recompute the sign on the combined direction: affine slopes may
        # have canceled, but their constants do not just XOR in that basis.
        delta=derivative(phase,a)
        assert not (delta-{0})
        equations.append((a,int(0 in delta)))
    chart=affine_space(equations,n)
    assert chart is not None  # Parseval guarantees at least one nonzero bin.
    return tuple(chart[2])


def restrict_weight(weight,equations):
    """Extend the restriction on the affine hull using its free physical bits."""
    out=frozenset(weight)
    for row,rhs in equations:
        pivot=1<<(row.bit_length()-1)
        replacement=set(bitlist(row^pivot))
        if rhs:
            replacement.add(0)
        out=substitute(out,pivot,replacement)
    return out


def _marginal(phase,n,forms,moments):
    """Joint parity weights, sharing signed derivative sums across queries."""
    spectrum=[]
    for i in range(1<<len(forms)):
        t=apply(forms,i)
        if t not in moments:
            moments[t]=quadratic_gap(derivative(phase,t),(1<<n)-1)
        spectrum.append(moments[t])
    denominator=1<<(n+len(forms))
    counts=walsh(spectrum)
    assert min(counts)>=0 and sum(counts)==denominator
    return tuple(Fraction(c,denominator) for c in counts)


def parity_marginal(phase,n,forms):
    """Probability of every joint pattern, including zeros, in index order.

    Bit j of the result index is the parity forms[j] on the measured frequency.
    Takes at most 2^len(forms)-1 quadratic sums; works for dependent forms too.
    """
    check_phase(phase,n,3)
    if any(f<0 or f.bit_length()>n for f in forms):
        raise ValueError('parity mask outside the register')
    return _marginal(phase,n,forms,{0:1<<n})


def remove_forbidden_pairs(phase,n,weight,moments):
    """Replace uv by an affine polynomial when a corner of (u,v) is absent."""
    out=set(weight)
    removed=0
    for term in sorted(m for m in weight if m.bit_count()==2):
        u,v=bitlist(term)
        probs=_marginal(phase,n,(u,v),moments)
        if 0 not in probs:
            continue
        corner=probs.index(0)
        out.remove(term)
        if not corner & 2:
            out.symmetric_difference_update({u})
        if not corner & 1:
            out.symmetric_difference_update({v})
        if corner==0:
            out.symmetric_difference_update({0})
        removed+=1
    return frozenset(out),removed


def simplify_local_components(phase,n,weight,moments):
    """Replace a component by an affine sign only on its positive-mass patterns.

    Disjoint component variables need not be independent in the quantum state.
    Each successful replacement is a pointwise identity on its support.
    """
    groups=[]
    for term in sorted(weight-{0}):
        touched=[i for i,mask in enumerate(groups) if mask & term]
        joined=term
        for i in reversed(touched):
            joined |= groups.pop(i)
        groups.append(joined)
    out=set(weight)
    replaced=0
    for mask in groups:
        component={t for t in weight if t & mask}
        if not any(t.bit_count()==2 for t in component):
            continue
        forms=essential(component,(1<<n)-1)
        if len(forms)>3:
            continue
        probs=_marginal(phase,n,forms,moments)
        pivots=[1<<(f.bit_length()-1) for f in forms]
        const_bit=1<<len(forms)
        equations=[(i|const_bit,value(component,apply(pivots,i)))
                   for i,p in enumerate(probs) if p]
        solution=affine_space(equations,len(forms)+1)
        if solution is None:
            continue
        coeff=solution[0]
        out.difference_update(component)
        out.symmetric_difference_update(bitlist(apply(forms,coeff & (const_bit-1))))
        if coeff & const_bit:
            out.symmetric_difference_update({0})
        replaced+=1
    return frozenset(out),replaced


@dataclass(frozen=True)
class Branch:
    expectation: Fraction
    equations: int
    method: str
    quadratic_sums: int
    removed_pairs: int = 0
    moment_sums: int = 0
    reduced_components: int = 0


def affine_answer(phase,n,weight,moments):
    sign=-1 if 0 in weight else 1
    form=sum(m for m in weight if m)
    if form not in moments:
        moments[form]=quadratic_gap(derivative(phase,form),(1<<n)-1)
    return Fraction(sign*moments[form],1<<n)


def best_chart(phase,n,weights):
    best=None
    for candidate in dict.fromkeys(map(frozenset,weights)):
        chart=discover(phase,candidate,n,0)
        if chart is None:
            return None,candidate
        if best is None or chart.d<best[0]:
            best=chart.d,candidate
    return best


def branch(phase,weight,n,max_d=None,parity_reducer=None):
    equations=support_equations(phase,n)
    reduced=restrict_weight(weight,equations)
    moments={0:1<<n}
    removed=components=0
    def result(avg,method,path_sums=0):
        count=len(moments)-1
        return Branch(avg,len(equations),method,count+path_sums,removed,count,components)
    if not any(m.bit_count()==2 for m in reduced):
        avg=affine_answer(phase,n,reduced,moments)
        return result(avg,'constant on support' if not reduced-{0} else 'single parity')
    d,candidate=best_chart(phase,n,(reduced,weight))
    if d is not None and d>0:
        if parity_reducer is not None:
            reduced,removed=parity_reducer(phase,n,reduced,moments)
            if removed:
                if not any(m.bit_count()==2 for m in reduced):
                    return result(affine_answer(phase,n,reduced,moments),'polar pair certificates')
                d,candidate=best_chart(phase,n,(candidate,reduced))
                if d is None:
                    return result(Fraction(0),'cancelled differences')
        simpler,physical=remove_forbidden_pairs(phase,n,reduced,moments)
        removed+=physical
        reduced,components=simplify_local_components(phase,n,simpler,moments)
        if removed or components:
            if not any(m.bit_count()==2 for m in reduced):
                return result(affine_answer(phase,n,reduced,moments),'local component certificates' if components else 'pair certificates')
            d,candidate=best_chart(phase,n,(candidate,reduced))
    if d is None:
        return result(Fraction(0),'cancelled differences')
    forms=essential(reduced,(1<<n)-1)
    if len(forms)<=min(3,d) and (max_d is None or len(forms)<=max_d):
        probabilities=_marginal(phase,n,forms,moments)
        # Each pivot column is a unit column in the reduced basis.
        pivots=[1<<(f.bit_length()-1) for f in forms]
        avg=sum(p*(-1 if value(reduced,apply(pivots,i)) else 1)
                for i,p in enumerate(probabilities))
        return result(avg,'local parity marginal')
    avg,_,count=signed_overlap(phase,candidate,n,0,max_d)
    return result(avg,'path differences',count)


def solve_phases(first,second,n,shift,offset=False,max_d=None,parity_reducer=None,*,branch_solver=branch):
    if n<1 or not 0<=shift<1<<n:
        raise ValueError('invalid width or shift')
    for phase in (first,second):
        check_phase(phase,n,3)
    if not shift:
        return Fraction(int(offset)),()
    weight,phases=readout_branches(first,second,n,shift)
    left,right=(branch_solver(f,weight,n-1,max_d,parity_reducer) for f in phases)
    expectation=(left.expectation-right.expectation)/2
    probability=(1+(expectation if offset else -expectation))/2
    assert 0<=probability<=1
    return probability,(left,right)


def solve(circuit,output,max_d=None,parity_reducer=None,*,branch_solver=branch):
    for data,prefix,mark1,middle,mark2,shift,offset in phase_blocks(circuit,output):
        n=len(data)
        mask=sum(1<<i for i,w in enumerate(data) if w in shift)
        try:
            first=predicate(data,prefix[n:],mark1)
            second=predicate(data,middle,mark2)
        except Unsupported:
            continue
        return solve_phases(first,second,n,mask,offset,max_d,parity_reducer,branch_solver=branch_solver)
    raise Unsupported('requires a verified two-phase layout and recoverable phases')
