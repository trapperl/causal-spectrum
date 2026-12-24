"""097. Select prefix length on separate boards, then export a byte predictor."""
from hashlib import sha256
import re

import numpy as np

import extend_inputs as grid
import lag_core
import lag_sand
import next_hidden as hidden
import shared_run


# Each example starts on a fresh board. Two commands share that board.
# Stride and path length are available to the simulator and oracle only.
LAWS = ((1,-2,1),(2,1,2),(0,2,3))
METHODS = ('compact','ten','oracle','shorter')
PIXELS = grid.SIDE**2


def _check(ok, label):
    if not ok:
        raise ValueError('Invalid pruning '+label)


def _target(start, cmd, law):
    dy,dx,steps = law
    out = start.copy()
    for bit,sign in enumerate((-1,1)):
        move = (cmd==bit)[:,None,None] & (start==1)
        for k in range(1,steps+1):
            d = sign*k*dy, sign*k*dx
            move &= np.roll(start==0,(-d[0],-d[1]),axis=(1,2))
        out[move] = 0
        out[np.roll(move,d,axis=(1,2))] = 1
    return out


def _oracle(law):
    dy,dx,steps = law
    return [grid.MIDDLE,grid.CMD]+[grid._address(k*dy,k*dx)
                                   for k in range(-steps,steps+1) if k]


def _size(cols):
    return (2*3**(len(cols)-1) if grid.CMD in cols else 3**len(cols))


def _export(model,cols):
    # One-byte width, one byte per column, then one byte per possible prediction.
    # Enumerate every legal combination, including keys absent from training.
    query = np.zeros((_size(cols),grid.CMD+1),'u1')
    rem = np.arange(len(query))
    for col in reversed(cols):
        rem,query[:,col] = np.divmod(rem,2 if col==grid.CMD else 3)
    pred = model.predict(query)
    blob = bytes([len(cols),*cols])+pred.tobytes()
    _check(np.array_equal(predict(blob,query),pred),'export mismatch')
    return blob


def predict(blob,x):
    """No voter, training examples or rule parameters are needed after export."""
    width = blob[0]
    cols = blob[1:width+1]
    _check(1<=width<=10 and len(set(cols))==width and max(cols)<=grid.CMD
           and len(blob)==1+width+_size(cols),'export layout')
    key = np.zeros(len(x),np.int32)
    for col in cols:
        radix = 2 if col==grid.CMD else 3
        _check(x[:,col].max()<radix and x.dtype==np.uint8,'input')
        key *= radix
        key += x[:,col]
    return np.frombuffer(blob,'u1',offset=1+width)[key]


def _fit(x,y,val,labels,seed,i):
    ex = lag_core.Experiment('cpu')
    rows = grid._sample(seed,i,len(x)//(2*PIXELS))
    order = list(map(int,ex.select(x[rows],y[rows],10,seed+i)))
    models,errors = [],[]
    for k in range(1,11):
        model = ex.fit(str(k),x,y,lag_sand._groups(order[:k]),3)
        models.append(model)
        errors.append(int(np.count_nonzero(model.predict(val)!=labels)))
    # No tolerance or law-specific stopping threshold. Prefer the shortest tie.
    pos = int(np.argmin(errors))
    learned = order[:pos+1]
    blobs = [_export(models[pos],learned),_export(models[-1],order)]
    record = dict(order=order,selected=learned,validation_errors=errors,
                  voter_bytes=[ex.records[str(k)]['stored_bytes'] for k in range(1,11)],
                  export_bytes=list(map(len,blobs)),
                  export_sha256=[sha256(blob).hexdigest() for blob in blobs])
    return record,models[pos],models[-1],models[max(0,pos-1)],blobs


def _lock(fitted,x):
    rec,model,ten,short,blobs,oracle = fitted
    compact,fixed = [predict(b,x) for b in blobs]
    _check(np.array_equal(compact,model.predict(x)) and np.array_equal(fixed,ten.predict(x)),
           'test export disagreement')
    forecasts = (compact,fixed,oracle.predict(x),short.predict(x))
    for f in forecasts:
        f.setflags(write=False)
    rec['prediction_sha256'] = {k:grid._hash(f) for k,f in zip(METHODS,forecasts,strict=True)}
    return forecasts


def _counts(start,truth,forecasts):
    shape = (-1,2,PIXELS)
    x,y = start.reshape(shape),truth.reshape(shape)
    changed = x!=y
    sensitive = y[:,0]!=y[:,1]
    cols = [changed.sum((1,2)),sensitive.sum(1)]
    for f in forecasts:
        p = f.reshape(shape)
        ok = p==y
        cols.extend([(changed & ok).sum((1,2)),(changed | (p!=x)).sum((1,2)),
                     (sensitive & ok.all(1)).sum(1)])
    return np.stack(cols,axis=1).tolist()


def _compare(score):
    return dict(mean={name:float(v.mean()) for name,v in zip(METHODS,score.T,strict=True)},
                paired={name:hidden._paired(score[:,0]-score[:,i])
                        for i,name in enumerate(METHODS) if i})


def _stats(records,n,valid):
    reports = []
    for law,rec in zip(LAWS,records,strict=True):
        order,cols = rec['order'],rec['selected']
        errors = rec['validation_errors']
        _check(len(order)==len(set(order))==10 and min(order)>=0 and max(order)<=grid.CMD
               and len(errors)==10 and 0<=min(errors)<=max(errors)<=valid*2*PIXELS
               and cols==order[:1+errors.index(min(errors))],'selection')
        _check(rec['export_bytes']==[1+len(c)+_size(c) for c in (cols,order)]
               and len(rec['voter_bytes'])==10 and min(rec['voter_bytes'])>0,'sizes')
        raw = np.asarray(rec['counts'])
        _check(raw.shape==(n,2+3*len(METHODS)) and raw.dtype.kind=='i'
               and 0<=raw.min() and raw.max()<=2*PIXELS,'shape')
        changed,sensitive = raw[:,0:1],raw[:,1:2]
        hits,union,both = raw[:,2:].reshape(n,len(METHODS),3).transpose(2,0,1)
        _check((changed>0).all() and not (changed%2).any() and (sensitive>0).all()
               and (sensitive<=PIXELS).all() and (hits<=changed).all()
               and (union>=changed).all() and (both<=sensitive).all(),'bounds')
        required = _oracle(law)
        compact,fixed = rec['export_bytes']
        reports.append(dict(law=list(law),required=required,exact=set(cols)==set(required),
                            activity=float(changed.mean()/(2*PIXELS)),
                            sensitivity=float(sensitive.mean()/PIXELS),
                            compact_bytes=compact,ten_bytes=fixed,ratio=fixed/compact,
                            motion=_compare(hits/union),action_pair=_compare(both/sensitive)))
    decision = dict(exposure=all(min(g['activity'],g['sensitivity'])>=.05 for g in reports),
                    recovery=all(g['exact'] for g in reports),
                    storage=all(g['ratio']>=8 for g in reports))
    for m in ('motion','action_pair'):
        def meets(row):
            pairs = row['paired']
            return (row['mean']['compact']>=.95 and pairs['shorter']['supported']
                    and all(pairs[k]['gain']-2*pairs[k]['se']>-.01 for k in ('ten','oracle')))
        decision[m] = all(meets(g[m]) for g in reports)
    decision['passed'] = all(decision.values())
    return dict(per_law=reports,decision=decision)


def run(seed,pilot=False):
    train,valid,n = (10,4,6) if pilot else (64,12,24)
    a,c = grid._paired(grid._scenes(seed,97001,train))
    b,d = grid._paired(grid._scenes(seed,97002,valid))
    x,val = grid._window(a,c),grid._window(b,d)
    models = []
    for i,law in enumerate(LAWS):
        y = _target(a,c,law).ravel()
        bundle = _fit(x,y,val,_target(b,d,law).ravel(),seed,i)
        oracle = lag_core.Experiment('cpu').fit('oracle',x,y,lag_sand._groups(_oracle(law)),3)
        models.append((*bundle,oracle))
    del x,val
    start,cmd = grid._paired(grid._scenes(seed,97003,n))
    _check(len({grid._hash(v) for z in (a,b,start) for v in z[::2]})==train+valid+n,'split')
    query = grid._window(start,cmd)
    forecasts = [_lock(f,query) for f in models]
    records = []
    for bundle,pred,law in zip(models,forecasts,LAWS,strict=True):
        truth = _target(start,cmd,law)
        rec = bundle[0]
        rec.update(truth_sha256=grid._hash(truth),counts=_counts(start,truth,pred))
        records.append(rec)
    return dict(seed=seed,pilot=pilot,train=train,valid=valid,boards=n,laws=records,
                scene_sha256=grid._hash(a,b,start),evidence_sha256=shared_run.digest(records),
                **_stats(records,n,valid))


def verify(result):
    r = result
    sizes = (10,4,6) if r['pilot'] else (64,12,24)
    _check((r['train'],r['valid'],r['boards'])==sizes and len(r['laws'])==len(LAWS),'sizes')
    scenes = [grid._paired(grid._scenes(r['seed'],97001+i,n))[0] for i,n in enumerate(sizes)]
    _check(grid._hash(*scenes)==r['scene_sha256']
           and shared_run.digest(r['laws'])==r['evidence_sha256'],'evidence')
    for rec in r['laws']:
        _check(set(rec['prediction_sha256'])==set(METHODS) and len(rec['export_sha256'])==2
               and all(re.fullmatch('[a-f0-9]{64}',s) for s in
                       [rec['truth_sha256'],*rec['prediction_sha256'].values(),
                        *rec['export_sha256']]),'digests')
    for k,v in _stats(r['laws'],sizes[-1],sizes[1]).items():
        _check(r[k]==v,'summary')
