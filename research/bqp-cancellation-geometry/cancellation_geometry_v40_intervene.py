"""Crossed edits, including ungated transfers, on both polar backgrounds."""
import json
from dataclasses import replace
from itertools import combinations

from cancellation_geometry_v40 import setup, edit
from cancellation_geometry_v38 import (
    discover,evaluate,probe_form,reverses_sign,rows,labels_of_weight,parity,
    quadratic_character,linear_combination,
)
from bqp_experiment_v5 import binary_kernel


def polar_projection(plan, terms, high):
    # Unknowns are the inner-mask coefficients of a general quadratic shift.
    # For every label of weight <=3, require B_a z(a) = 0. This is complete
    # because the polar entries have degree one and z degree at most two.
    d=plan.d
    mons=[m for w in (0,1,2) for m in labels_of_weight(8,w)]
    columns=[sum(1<<(d*j) for j,m in enumerate(mons) if a&m==m) for a in range(256)]
    polar=[]
    for w in range(4):
        for a in labels_of_weight(8,w):
            rr,_=probe_form(plan,terms,(high<<8)|a)
            polar.extend(columns[a]*r for r in rr if r)
    basis=list(binary_kernel(polar,(1<<(d*len(mons)))-1))
    return columns,basis


def project(packed,basis):
    return sum(parity(packed&v)<<i for i,v in enumerate(basis))


def profiles(plan,terms,atoms,high):
    columns,basis=polar_projection(plan,terms,high)
    visible=set()
    rows_by_label=[]
    for w in range(6):
        for a in labels_of_weight(8,w):
            label=(high<<8)|a
            rr,linear=probe_form(plan,terms,label)
            char=quadratic_character(rr,(1<<plan.d)-1)^linear
            r=project(columns[a]*char,basis)
            rows_by_label.append((a,r))
            for i,(gate,b) in enumerate(atoms):
                if i not in visible and label&gate==gate and project(columns[a]*b,basis):
                    visible.add(i)
    # A contradiction: requiring each of an odd number of these evaluated
    # sign characters to equal one conflicts with their xor being zero.
    pivots={}
    witness=None
    for a,row in rows_by_label:
        members=1<<a
        while row:
            j=row.bit_length()-1
            if j not in pivots:
                pivots[j]=row,members
                break
            left,tag=pivots[j]
            row ^= left
            members ^= tag
        else:
            if members.bit_count()%2:
                witness=[i for i in range(256) if members>>i&1]
                break
    if witness:
        selected=set(witness)
        check=0
        for a,r in rows_by_label:
            if a in selected:
                check ^= r
        assert check==0 and len(witness)%2
    return dict(dimension=len(basis),visible=sorted(visible),contradiction=witness)


def run():
    plan,terms,atoms,pairs=setup()
    critical=[i for i,(g,b) in enumerate(atoms) if (g,b) in ((1<<10,1<<14),(1<<11,1<<37))]
    assert len(critical)==2
    remaining=set(range(len(atoms)))-set(critical)
    tests={'native_hard':terms,'gates_only':edit(terms,atoms,critical),
           'other_14':edit(terms,atoms,remaining),'all_changes':edit(terms,atoms,range(len(atoms)))}
    for name,ids in [('inner14',[14]),('inner37',[37]),('both_unconditionally',[14,37])]:
        changed=terms.copy()
        for j in ids:
            changed[0]=changed.get(0,0)^(1<<j)
        tests[name]=changed
    for background in (0,1):
        p=replace(plan,initial_matrix=plan.initial_matrix ^ (plan.matrix_deltas[15] if background else 0))
        for g in pairs:
            passed={}
            nonzero_counts={}
            for name,modified in tests.items():
                form,_=discover(p,modified,8,g,2)
                passed[name]=form is not None
                nonzero_counts[name]=0
                if form is not None:
                    for low in range(256):
                        rr,l=probe_form(p,modified,(g<<8)|low)
                        assert reverses_sign(rr,l,evaluate(form,low,2,8))
            # Determine whether any failure represents an actual nonzero
            # member, independently of bounded-degree formula discovery.
            from cancellation_geometry_v17 import qgap
            for name,ok in passed.items():
                if not ok:
                    for low in range(256):
                        rr,l=probe_form(p,tests[name],(g<<8)|low)
                        nonzero_counts[name]+=int(qgap(rr,l,0)!=0)
            detail=profiles(p,terms,atoms,g)
            assert passed['native_hard']==(detail['contradiction'] is None)
            print(json.dumps(dict(group=g,polar=background,passed=passed,nonzero_members=nonzero_counts,**detail)),flush=True)


if __name__=='__main__':
    run()
