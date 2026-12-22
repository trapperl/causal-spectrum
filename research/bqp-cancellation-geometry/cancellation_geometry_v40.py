"""Counterfactual edits of the linear term on the 32 matched group pairs."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

from cancellation_geometry_v38 import (
    NullSpaceSearch, bitlist, circuit_cases, compile_stream, coordinate_cover,
    discover, evaluate, linear_support, probe_form, reverses_sign, qgap,
)


def setup():
    _,phase,mask,_=next(c for c in circuit_cases(True) if c[0]==280914)
    n=mask.bit_count()
    cover,_,_=coordinate_cover(phase,n)
    basis,_=NullSpaceSearch(phase,n).discover(cover)
    plan=compile_stream(phase,n,basis)
    terms=linear_support(plan)
    selector=1<<15
    atoms=sorted((m^selector,b) for m,v in terms.items() if m&selector for b in bitlist(v))
    pairs=json.loads(Path(__file__).with_name('cancellation_geometry_v39_labels.json').read_text())['unsuccessful']
    return plan,terms,atoms,pairs


def edit(terms,atoms,indices):
    changed=terms.copy()
    for index in indices:
        mask,b=atoms[index]
        changed[mask]=changed.get(mask,0)^b
    return changed


def inspect(plan, terms, high, verify):
    form,_=discover(plan,terms,8,high,2)
    if verify and form is not None:
        for low in range(256):
            rr,linear=probe_form(plan,terms,(high<<8)|low)
            assert reverses_sign(rr,linear,evaluate(form,low,2,8))
    return form is not None


def screen():
    plan,terms,atoms,pairs=setup()
    ids=set(range(len(atoms)))
    result=dict(atoms=atoms,pairs=pairs,screens={})
    edits={'none':set(),'all':ids}
    for i in sorted(ids):
        edits[f'add_{i}']={i}
        edits[f'omit_{i}']=ids-{i}
    for name,indices in edits.items():
        changed=edit(terms,atoms,indices)
        result['screens'][name]=[g for g in pairs if inspect(plan,changed,g,False)]
    assert not result['screens']['none'] and result['screens']['all']==pairs
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    screen()
