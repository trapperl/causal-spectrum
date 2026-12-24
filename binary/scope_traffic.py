"""107. Two moving materials, including simultaneous attempts at one destination."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch as graph
import scope_coverage
import scope_range
import scope_state
import shared_run


STEPS, WORLDS = 32, 16
CELLS = 2*grid.SIDE**2
VECTORS = tuple((y,x) for y in range(-3,4) for x in range(-3,4) if y or x)
METHODS = ('both8','both32','free8','swapped')
EVENTS = ('move','contest','foreign')
SWAP = np.array([0,2,1],'u1')


def _check(ok):
    if not ok:
        raise ValueError('Invalid traffic study')


def _sources():
    return {Path(m.__file__).name:sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (scope_state,scope_range,scope_coverage)}


def _draw(seed,i):
    rng = np.random.default_rng([seed,107001,i])
    a = VECTORS[int(rng.integers(len(VECTORS)))]
    options = [v for v in VECTORS if a[0]*v[1]!=a[1]*v[0]]
    b = options[int(rng.integers(len(options)))]
    def scene():
        ra,rb = rng.integers(13,24,2)
        draw = rng.integers(100,size=(64,64))
        return (draw<ra).astype('u1')+2*(draw>=100-rb).astype('u1')
    calibration = scene()[None]
    test = np.stack([scene()]*2)
    bits = rng.integers(2,size=16,dtype='u1')
    actions = np.column_stack((bits,1-bits)).ravel()
    bits = rng.integers(2,size=STEPS,dtype='u1')
    return (a,b),calibration,actions,test,np.column_stack((bits,1-bits))


def _shift(x,v,sign):
    return np.roll(x,(sign*v[0],sign*v[1]),axis=(-2,-1))


def _step(x,cmd,vectors):
    # Simultaneous proposals read the old board. Only unique arrivals move.
    out = x.copy()
    for bit,sign in enumerate((-1,1)):
        part = cmd==bit
        if not part.any():
            continue
        frame = x[part]
        a,b = [_shift(frame==j,v,sign) for j,v in enumerate(vectors,1)]
        unique = (a^b)&(frame==0)
        new = frame.copy()
        for j,(candidate,v) in enumerate(zip((a,b),vectors,strict=True),1):
            arrive = candidate&unique
            new[_shift(arrive,v,-sign)] = 0
            new[arrive] = j
        out[part] = new
    return out


def _stream(start,actions,vectors):
    frames = [start]
    for cmd in actions:
        frames.append(_step(frames[-1],cmd.reshape(1),vectors))
    seq = np.vstack(frames)
    return grid._window(seq[:-1],actions),seq[1:].ravel()


def _lock(x,y,seed,test,cmds):
    paths,records = {},{}
    for k in METHODS[:-1]:
        n = (32 if k=='both32' else 8)*grid.SIDE**2
        rule = scope_state.fit(x[:n],y[:n],seed,'free' if k=='free8' else 'both')
        cooked,predict = scope_range._compile(rule)
        paths[k] = graph.forecast(cooked,test,cmds,predict)
        root,nodes = rule
        records[k] = dict(root=root,nodes=nodes.tolist(),nbytes=2+nodes.nbytes)
        if k=='both8':
            # Same graph, but the relation between the two symbols and the
            # fitted motions is reversed. Undo the relabeling before scoring.
            paths['swapped'] = SWAP[graph.forecast(cooked,SWAP[test],cmds,predict)]
            paths['swapped'].setflags(write=False)
    records['swapped'] = dict(reuse='both8')
    for k,p in paths.items():
        records[k]['path_sha256'] = grid._hash(p)
    return paths,records


def _events(before,cmds,vectors,correct):
    # correct covers both endpoints in time. For each destination also check
    # the originating cell(s), requiring both sources on contested proposals.
    total = np.zeros((3,2),int)
    for bit,sign in enumerate((-1,1)):
        x = before[cmds==bit]
        ok = correct[cmds==bit]
        a,b = [_shift(x==j,v,sign) for j,v in enumerate(vectors,1)]
        oa,ob = [_shift(ok,v,sign) for v in vectors]
        moves = (a^b)&(x==0)
        contests = a&b&(x==0)
        blocked = (a&(x==2))|(b&(x==1))
        for j,(event,source_ok) in enumerate(((moves,np.where(a,oa,ob)),
                                              (contests,oa&ob),
                                              (blocked,np.where(x==2,oa,ob)))):
            total[j] += (event.sum(),(event&ok&source_ok).sum())
    return total.tolist()


def _trial(seed,i):
    vectors,start,actions,test,cmds = _draw(seed,i)
    x,y = _stream(start,actions,vectors)
    paths,records = _lock(x,y,seed+i,test,cmds)
    truth = graph.forecast(vectors,test,cmds,lambda v,x,c:_step(x,c,v))
    old = np.concatenate([test[None],truth[:-1]])
    active = truth[-1]!=old[-1]
    _check(all(np.all((truth==j).sum((2,3))==(test==j).sum((1,2))) for j in (1,2)))
    for k,p in paths.items():
        right = p==truth
        exact = right.copy()
        exact[1:] &= right[:-1]
        records[k].update(events=_events(old,cmds,vectors,exact),
                          errors=(~right).sum((0,2,3)).tolist(),
                          hit=int((active&exact[-1]).sum()),
                          union=int((active|(p[-2]!=p[-1])).sum()))
    return dict(vectors=list(map(list,vectors)),data=grid._hash(start,actions,test,cmds),
                train=grid._hash(y),truth=grid._hash(truth),active=int(active.sum()),
                models=records)


def _stats(worlds):
    scores,entries = {},{}
    n = len(worlds)
    for k in METHODS:
        data = [w['models'][k] for w in worlds]
        for row,w in zip(data,worlds,strict=True):
            _check(0<=row['hit']<=w['active']<=row['union']<=CELLS and row['union']>0
                   and len(row['errors'])==2 and 0<=min(row['errors'])<=max(row['errors'])<=STEPS*4096)
        counts = np.asarray([r['events'] for r in data])
        _check(counts.shape==(n,3,2) and counts.dtype.kind=='i' and counts.min()>=0
               and counts.max()<=CELLS*STEPS and np.all(counts[:,:,0]>=counts[:,:,1]))
        if k=='both8':
            exposure = counts[:,:,0]
            _check(exposure.min()>0)
        _check(np.array_equal(exposure,counts[:,:,0]))
        exact = (np.asarray([r['errors'] for r in data])==0).mean(1)
        values = dict(paths=exact,terminal=np.array([r['hit']/r['union'] for r in data]))
        values.update({event:counts[:,j,1]/exposure[:,j] for j,event in enumerate(EVENTS)})
        entries[k] = values
        scores[k] = dict(exact_paths=int(exact.sum()*2),
                         **{key:float(v.mean()) for key,v in values.items()})
        if k!='swapped':
            scores[k]['median_bytes'] = float(np.median([r['nbytes'] for r in data]))
    differences = {k:{key:next_hidden._paired(v-entries[k][key])
                      for key,v in entries['both8'].items()} for k in METHODS[1:]}
    avg = scores['both8']
    activity = float(np.mean([w['active'] for w in worlds])/CELLS)
    decision = dict(exposure=activity>=.05 and int(exposure[:,1].min())>=100,
                    paths=avg['paths']>=.80,terminal=avg['terminal']>=.98,
                    interactions=min(avg[x] for x in EVENTS)>=.95,
                    control=all(differences['swapped'][k]['supported']
                                for k in ('terminal',*EVENTS)),
                    retained=all(differences['free8'][k]['gain']-
                                 2*differences['free8'][k]['se']>-.02
                                 for k in ('terminal',*EVENTS)))
    decision['passed'] = all(decision.values())
    return dict(scores=scores,paired=differences,activity=activity,
                events=dict(zip(EVENTS,exposure.sum(0).tolist(),strict=True)),decision=decision)


def run(seed,pilot=False):
    worlds = [_trial(seed,i) for i in range(2 if pilot else WORLDS)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,sources=_sources(),
                digest=shared_run.digest(worlds),**_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(r['sources']==_sources() and r['digest']==shared_run.digest(worlds)
           and len(worlds)==(2 if r['pilot'] else WORLDS))
    for i,w in enumerate(worlds):
        v,*inputs = _draw(r['seed'],i)
        _check(w['vectors']==list(map(list,v)) and w['data']==grid._hash(*inputs)
               and set(w['models'])==set(METHODS))
        for k in METHODS[:-1]:
            record = w['models'][k]
            nodes = record['nodes']
            _check(0<=record['root']<3+len(nodes) and record['nbytes']==2+8*len(nodes))
            for j,(a,*refs) in enumerate(nodes):
                _check(0<=a<=grid.CMD and len(refs)==3 and 0<=min(refs)<=max(refs)<j+3)
    for k,value in _stats(worlds).items():
        _check(r[k]==value)
