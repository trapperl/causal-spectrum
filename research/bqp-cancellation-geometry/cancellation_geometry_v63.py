"""Classically sampleable parity projections and exact quadratic identities."""
from fractions import Fraction
from itertools import combinations

from bqp_experiment_v5 import binary_kernel, bitlist
from cancellation_geometry_v9 import mul
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v25 import essential
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v51 import apply, basis
from cancellation_geometry_v61 import Branch, branch as previous_branch, solve as gate_solve
from cancellation_geometry_v62 import reduce_polar_pairs


def projection(phase,weight,n):
    """Factor the readout through W and certify that F is affine on W-cosets."""
    forms=essential(weight,(1<<n)-1)
    gradients=[derivative(phase,a) for a in forms]
    for i,g in enumerate(gradients):
        if any(derivative(g,b) for b in forms[:i]):
            return None
    # Each pivot column of this reduced row basis is a unit vector.
    pivots={1<<(a.bit_length()-1):1<<i for i,a in enumerate(forms)}
    pivot_mask=sum(pivots)
    chart={sum(pivots[b] for b in bitlist(t)) for t in weight
           if not t & ~pivot_mask}
    return forms,gradients,chart


def pull_term(term,gradients):
    if not term:
        return {0}
    bits=list(bitlist(term))
    first=gradients[bits[0].bit_length()-1]
    if len(bits)==1:
        return first
    return mul(first,gradients[bits[1].bit_length()-1])


def branch(phase,weight,n,max_d=None,parity_reducer=None):
    proj=projection(phase,weight,n)
    if proj is not None:
        _,gradients,chart=proj
        pulled=set()
        for t in chart:
            pulled.symmetric_difference_update(pull_term(t,gradients))
        if all(t.bit_count()<=2 for t in pulled):
            if not pulled-{0}:
                return Branch(Fraction((-1)**(0 in pulled)),0,'constant derivative readout',0)
            avg=Fraction(quadratic_gap(pulled,(1<<n)-1),1<<n)
            return Branch(avg,0,'quadratic derivative readout',1)
    return previous_branch(phase,weight,n,max_d,reduce_polar_pairs)


def solve(circuit,output,max_d=None):
    return gate_solve(circuit,output,max_d,branch_solver=branch)


def polar_columns(poly,k):
    cols=[0]*k
    for t in poly:
        if t.bit_count()==2:
            i,j=bitlist(t)
            cols[i.bit_length()-1]^=j
            cols[j.bit_length()-1]^=i
    return cols


def parity_planes(phase,weight,n):
    """Return certified candidate planes from the algebra of quadratic identities.

    Require invertible readout polar matrix and simultaneous binary projectors.
    Each returned plane also has an explicit quadratic identity with that polar
    image. The gate solver can decide a readout without constructing this list.
    """
    proj=projection(phase,weight,n)
    if proj is None:
        return ()
    forms,gradients,chart=proj
    k=len(forms)
    atoms=[1<<i for i in range(k)]
    h=polar_columns(chart,k)
    if not k or len(basis(h))!=k:
        return ()
    inverse=[affine_space([(row,int(i==j)) for j,row in enumerate(h)],k)[0]
             for i in range(k)]
    terms=[0]+atoms+[a|b for a,b in combinations(atoms,2)]
    rows={}
    for j,t in enumerate(terms):
        for monomial in pull_term(t,gradients):
            rows[monomial]=rows.get(monomial,0)|(1<<j)
    relations=list(binary_kernel(rows.values(),(1<<len(terms))-1))
    # If K and H are the polar matrices, K H^{-1} acts on parity masks.
    spaces=[atoms]
    polars=[]
    for relation in relations:
        q=[terms[b.bit_length()-1] for b in bitlist(relation)]
        polars.append(polar_columns(q,k))
    for mat in polars:
        op=[apply(mat,col) for col in inverse]
        new=[]
        for space in spaces:
            images=[apply(op,v) for v in space]
            # An invariant summand on which op is idempotent splits into image
            # and kernel. Decline incompatible operators on other inputs.
            if len(basis(space+images))!=len(space) or any(
                    apply(op,v)!=v for v in images):
                return ()
            for side in (images,[u^v for u,v in zip(space,images)]):
                block=basis(side)
                if block:
                    new.append(block)
        spaces=new
    # Look for a relation whose entire polar image lies inside each plane.
    planes=[]
    for space in spaces:
        if len(space)!=2:
            continue
        ann=list(binary_kernel(space,(1<<k)-1))
        equations=[sum(((col[i]&a).bit_count()%2)<<j for j,col in enumerate(polars))
                   for i in range(k) for a in ann]
        for coeff in binary_kernel(equations,(1<<len(polars))-1):
            rel=apply(relations,coeff)
            poly=[terms[b.bit_length()-1] for b in bitlist(rel)]
            if len(basis(polar_columns(poly,k)))!=2:
                continue
            # The affine part of a relation could involve an outside parity.
            if len(basis(space+list(essential(poly,(1<<k)-1))))!=2:
                continue
            planes.append(tuple(apply(forms,v) for v in space))
            break
    return tuple(planes)
