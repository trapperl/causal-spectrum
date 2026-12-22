"""Look for one fast assignment explaining both failures in the XOR table."""
from dataclasses import replace
import json

from cancellation_geometry_v40 import setup
from cancellation_geometry_v40_intervene import polar_projection, project
from cancellation_geometry_v38 import probe_form, quadratic_character


def run():
    plan,terms,_,pairs=setup()
    for side in (0,1):
        p=replace(plan,initial_matrix=plan.initial_matrix^(plan.matrix_deltas[15] if side else 0))
        for high in pairs:
            column,basis=polar_projection(p,terms,high)
            examples=[]
            for a,lane in enumerate(column):
                rr,lin=probe_form(p,terms,(high<<8)|a)
                native=project(lane*(lin^quadratic_character(rr,(1<<p.d)-1)),basis)
                first=project(lane*(1<<14),basis)
                second=project(lane*(1<<37),basis)
                if native==0 and first==second and first!=0:
                    examples.append(a)
            print(json.dumps(dict(polar=side,group=high,common_obstructions=examples)),flush=True)

if __name__=='__main__':
    run()
