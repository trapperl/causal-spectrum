"""R58 follow-up: a frozen fresh seed stream and repeated target timing blocks."""
from collections import Counter
from fractions import Fraction
import json
from cancellation_geometry_v57 import reference, route
from cancellation_geometry_v58 import circuit, reduce_circuit, run_case


def emit(row):
    print(json.dumps(row,default=str),flush=True)


if __name__=='__main__':
    with open('cancellation_geometry_v57_results.jsonl') as stream:
        target=next(r for r in map(json.loads,stream) if r.get('seed')==770047)
    for block in range(5):
        emit(dict(kind='timing',block=block,**run_case(target)))
    for n in (8,10,12):
        selected,screened=Counter(),Counter()
        for i in range(500):
            seed=860000+n*1000+i
            gates=circuit(n,seed)
            p,_=reference(gates,0)
            side='NO' if p<=Fraction(1,3) else 'YES' if p>=Fraction(2,3) else 'gap'
            screened[side]+=1
            if side=='gap' or selected[side]==2:
                continue
            selected[side]+=1
            row=dict(seed=seed,data_wires=n,side=side,p=p,panel='validation')
            exact,residual=reduce_circuit(gates)
            if residual is None:
                assert exact==p
                row['status']='exact in preprocessing'
            else:
                old,values,_=route(residual,False)
                if 'label' in old:
                    assert old['label']==side and old['interval'][0]<=p<=old['interval'][1]
                if values is None:
                    row['status']='budget'
                elif old['cells'] != 4 or not values[3][1]:
                    row['status']='no positive-cost final cell needed'
                else:
                    row.update(run_case(row))
            emit(dict(kind='validation',**row))
            if selected['YES']==selected['NO']==2:
                break
        emit(dict(kind='sampling',data_wires=n,selected=selected,screened=screened))
