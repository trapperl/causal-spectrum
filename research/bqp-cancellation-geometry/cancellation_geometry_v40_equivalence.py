"""Test whether two successful edits really act alike on candidate flips."""
from collections import Counter
import json
from dataclasses import replace
from cancellation_geometry_v40 import setup
from cancellation_geometry_v40_intervene import polar_projection,project
from cancellation_geometry_v38 import probe_form,discover,evaluate,reverses_sign,rows
from cancellation_geometry_v33 import affine_space


def run():
    plan,terms,_,pairs=setup()
    change=(1<<14)|(1<<37)
    # A fixed inner reindexing would add this same linear term for every label.
    eq=[]
    for j,m in enumerate((plan.initial_matrix,*plan.matrix_deltas)):
        eq.extend((r,(change>>i)&1 if j==0 else 0) for i,r in enumerate(rows(m,plan.d)))
    global_shift=affine_space(eq,plan.d)
    for bkg in (0,1):
        p=replace(plan,initial_matrix=plan.initial_matrix^(plan.matrix_deltas[15] if bkg else 0))
        for high in pairs:
            columns,basis=polar_projection(p,terms,high)
            identical=sum(not project(c*change,basis) for c in columns)
            changed=terms.copy()
            changed[0]=changed.get(0,0)^(1<<14)
            f,_=discover(p,changed,8,high,2)
            assert f is not None
            same_rule=sum(not ((evaluate(f,a,2,8)&change).bit_count()%2) for a in range(256))
            print(json.dumps(dict(polar=bkg,group=high,labels_equivalent_on_all_candidates=identical,
                                  labels_reusing_first_rule=same_rule,global_inner_reindex=global_shift is not None)))
if __name__=='__main__':
    run()
