"""Can a single fast coordinate select between two quadratic flip formulas?"""
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

from cancellation_geometry_v38 import (
    NullSpaceSearch, circuit_cases, compile_stream, coordinate_cover, discover,
    evaluate, linear_support, probe_form, reverses_sign, labels_of_weight,
)


def permute(x, axes):
    return sum(((x>>old)&1)<<new for new,old in enumerate(axes))


def run():
    seed,phase,mask,_=next(c for c in circuit_cases(True) if c[0]==280914)
    n=mask.bit_count()
    cover,_,_=coordinate_cover(phase,n)
    space,_=NullSpaceSearch(phase,n).discover(cover)
    plan=compile_stream(phase,n,space)
    terms=linear_support(plan)
    ref=Path(__file__).with_name('cancellation_geometry_v39_labels.json')
    wanted=json.loads(ref.read_text())['unsuccessful']
    assert len(wanted)==32
    solved={}
    def check(high, f):
        for low in range(256):
            rr,linear=probe_form(plan,terms,(high<<8)|low)
            assert reverses_sign(rr,linear,f(low))
    start=perf_counter()
    for axis in range(8):
        axes=[i for i in range(8) if i!=axis]+[axis]+list(range(8,plan.k))
        swapped=replace(plan,matrix_deltas=tuple(plan.matrix_deltas[i] for i in axes))
        coefficients={permute(m,axes):v for m,v in terms.items()}
        for high in wanted:
            if high in solved:
                continue
            forms=[]
            for side in (0,1):
                form,_=discover(swapped,coefficients,7,(high<<1)|side,2)
                if form is None:
                    break
                forms.append(form)
            if len(forms)==2:
                def selected(low):
                    a=permute(low,axes)
                    return evaluate(forms[a>>7],a&127,2,7)
                check(high,selected)
                solved[high]=dict(selector=axis,formulas=forms)
    conditional_s=perf_counter()-start
    print(json.dumps(dict(test='conditional',target=len(wanted),found=len(solved),
                          elapsed_with_verification_s=conditional_s,witnesses=solved)),flush=True)
    # This family of conditional rules is only a subset of degree three.
    # Test the remaining groups over all coefficient masks, including triples.
    remaining=[g for g in wanted if g not in solved]
    cubic={}
    start=perf_counter()
    monomials=[m for w in (1,2,3) for m in labels_of_weight(8,w)]
    for high in remaining:
        form,_=discover(plan,terms,8,high,3)
        if form is not None:
            def cubic_shift(low):
                base,coeff=form
                for m,z in zip(monomials,coeff):
                    if low&m==m:
                        base^=z
                return base
            check(high,cubic_shift)
            cubic[high]=form
    print(json.dumps(dict(test='unrestricted_degree_three_on_remainder',target=len(remaining),
                          found=len(cubic),elapsed_with_verification_s=perf_counter()-start,
                          witnesses=cubic)),flush=True)


if __name__=='__main__':
    run()
