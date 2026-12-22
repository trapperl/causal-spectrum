"""Exploratory shift search using compact keys. No new access to old images."""
import argparse
import json
from pathlib import Path

import numpy as np

from .assoc_experiment import arrays,calibrate,correct,labelled,load,tally
from .assoc_match import eligible,pick_threshold,rank,terms
from .model import JEPA
from .train import SEEDS

VARIANTS=('projected','shift','shift_magnitude','pixel_shift')


def backmap(teacher):
    # Linear least-squares approximation. The tanh nonlinearity remains unmodeled.
    w=teacher.teacher['w'].reshape(4,256,-1).sum(0).astype(float)
    return np.linalg.pinv(w.T)


def axes(mapping,planes):
    projected=mapping @ planes
    u,s,vt=np.linalg.svd(projected,full_matrices=False)
    bases=u @ vt
    bases[s[:,-1]<1.e-12]=0.
    return bases


def shifts(plane):
    grid=plane.reshape(16,16,2)
    for delta in ((0,0),(0,8),(8,0),(8,8)):
        yield np.roll(grid,delta,axis=(0,1)).reshape(256,2)


def shifted_scores(old_basis,old_moments,new_basis,new_moments,m):
    if m<3 or m>16:
        return np.zeros((3,len(old_basis)))
    k=m-3
    candidates=[]
    for basis in shifts(new_basis):
        p,agree=terms(old_basis,old_moments[:,k],basis,new_moments[k],m)
        candidates.append((p*agree, p*np.abs(old_moments[:,k])*abs(new_moments[k])))
    vals=np.asarray(candidates)
    return vals[0,0],vals[:,0].max(axis=0),vals[:,1].max(axis=0)


def retrieve(folder,seed,mapping):
    old=arrays(folder/f'{seed}-store.npz')
    qs=arrays(folder/f'{seed}-queries.npz')
    before=axes(mapping,old['basis'])
    after=axes(mapping,qs['basis'])
    output=[]
    for i,plane in enumerate(after):
        k=int(qs['count'][i])
        fixed,shift,rot=shifted_scores(before,old['moments'],plane,qs['moments'][i],k)
        _,pixel,_=shifted_scores(old['pixel_basis'],old['pixel_moments'],qs['pixel_basis'][i],
                                 qs['pixel_moments'][i],k)
        values=dict(projected=fixed,shift=shift,shift_magnitude=rot,pixel_shift=pixel)
        output.append(dict(count=k,strength=float(qs['strength'][i]),
                           rankings={name:rank(old['tokens'],v) for name,v in values.items()}))
    return output


def examples(folder,mappings):
    predictions={s:retrieve(folder,s,mappings[s]) for s in SEEDS}
    rows=[]
    for s,items in predictions.items():
        truth=arrays(folder/f'{s}-truth.npz')
        for j,result in enumerate(items):
            rows.append(dict(kind=str(truth['kind'][j]),target=str(truth['target'][j]),
                             truth=int(truth['count'][j]),result=result))
    return rows


def fit(events):
    thresholds={}
    for m in VARIANTS:
        v,u=[],[]
        for e in events:
            token,score=e['result']['rankings'][m]
            if token is not None and eligible(e['result']):
                v.append(score)
                u.append(1 if correct(e,token) else -2)
        thresholds[m]=pick_threshold(v,u)
    return thresholds


def summary(rows,cuts):
    grouped={tag:[e for e in rows if e['kind']==tag] for tag in sorted({r['kind'] for r in rows})}
    grouped['negatives']=[e for e in rows if e['kind'] not in ('return','moved','rotated')]
    for k in sorted({e['truth'] for e in rows if e['kind']=='moved'}):
        grouped[f'moved_{k}']=[e for e in rows if e['kind']=='moved' and e['truth']==k]
    return {m:{tag:tally(group,m,cut) for tag,group in grouped.items()} for m,cut in cuts.items()}


def evaluate(out,switches):
    mappings={s:backmap(JEPA.load(switches/f'{s}-baseline'/'step-320.npz')) for s in SEEDS}
    fit_rows=examples(out/'fit',mappings)
    cuts=fit(fit_rows)
    report=dict(thresholds=cuts,fit=summary(fit_rows,cuts))
    report['queue']=summary(examples(out/'queue',mappings),cuts)
    report['transfer']=summary(examples(out/'transfer',mappings),cuts)
    prior=load(out/'thresholds.json')['thresholds']
    original=summary(labelled(out/'transfer'),prior)
    report['transfer'].update(original)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/association'))
    p.add_argument('--switches',type=Path,default=Path('runs/switches'))
    args=p.parse_args()
    result=evaluate(args.out,args.switches)
    (args.out/'shift.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    for split in ('queue','transfer'):
        for m,record in result[split].items():
            print(split,m,'moved',record['moved'],'negative links',record['negatives']['false'])
