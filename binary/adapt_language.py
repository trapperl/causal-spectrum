"""087. Trust long matches according to their support in the frozen prose table."""
from hashlib import sha256
import re
from time import perf_counter_ns

import numpy as np

import expand_corpus as corpus
import expand_language as old
import expand_sample as reader
from expand_tables import six, SCALE, SHRINK
import next_memory as mem
import shared_run as base
from shared_audit import _check, _close, _pair

METHODS = ('six','twelve','fixed','adaptive')
PAIRS = (('adaptive','six'),('adaptive','twelve'),('adaptive','fixed'),
         ('fixed','six'),('twelve','six'))
CAP = 17
# The 085 raw table and complete paired score stream must replay exactly.
PROSE = ('68ef4495c3bf7406d680d138f18cddee27bb3e2115687e64e0f8ba04f3168046',
         '7d6870d6bd75760b269c38329dd9a5e61a7555d5ce7be3a033780f0752704c82')
PINS = {
    'reports': (
        ('11456f28d3404143d819f6c50fcf2dc70c89808c4956f6a9885c321823ec194f',1.8510567306994978),
        ('7f75ecf6dbc2f40b41bda00776c8d53565f882efe338e0dfb7f5ef371eb8995c',1.9548180367218038)),
    'transfer': (
        ('4f9746c0e35b7c9f37d2f973bb647f36466a964db3d36f42f4d982130f627f87',1.8164166627912322),
        ('ff30164516a0996da0fa2fbdc45f670593a78a2e09ef44e9cb28326f3087db1c',1.9970716526815326)),
}


def _support(mass):
    """Recover min(n,17) from the deepest matching row's unshifted vote sum.

    The sum S of floor(65536*c_i/(n+2)) differs from 65536*n/(n+2)
    by <256, even when zero votes are dropped. Adjacent ideal masses through
    n=17 differ by at least 383. Thus ceil(2*S/(65536-S)) is exact through
    17 and never below 17 thereafter. A zero mass means no long match.
    """
    n = (SHRINK*mass+SCALE-mass-1)//(SCALE-mass)
    return n.clip(0,CAP)


def _lookup(model,x):
    """Follow 085 parent addresses. Retain only the last hit beyond six bytes."""
    cuda = model.device=='cuda'
    if cuda:
        import torch
        cols = six._tensor(x.T)
        rows = torch.arange(len(x),device='cuda')
    else:
        cols = x.T.astype(np.int64)
        rows = np.arange(len(x))
    prefix = mass = rows*0
    for j,col in enumerate(cols,1):
        prefix = (prefix<<8)+col
        if j<6:
            continue
        keys,votes,_ = model.tables[j-1]
        xp = torch if cuda else np
        start = xp.searchsorted(keys,prefix<<8)
        length = xp.searchsorted(keys,(prefix+1)<<8)-start
        prefix = xp.where(length>0,start,-1)
        if j==6:
            continue
        base_index = start+length-length.cumsum(0)
        if cuda:
            row = torch.repeat_interleave(length)
            pos = torch.arange(len(row),device='cuda')+base_index[row]
            value = votes[pos].to(torch.int64)+six.BIAS
            total = torch.zeros_like(mass).index_add_(0,row,value)
        else:
            row = np.repeat(rows,length)
            pos = np.arange(len(row))+base_index[row]
            total = np.zeros_like(mass)
            np.add.at(total,row,votes[pos].astype(np.int64)+six.BIAS)
        mass = xp.where(length>0,total,mass)
    return _support(mass)


def _blend(a,b,n):
    """Integer convex mixtures of the two *normalized* reader distributions.

    Each depth adds at most SCALE times its shift multiplier. The reader at
    most doubles mass. Short total <= 2*(64*SCALE+256), long total <=
    2*(3072*SCALE+256) because the final two shifts are both 10. Multiplying
    both totals by each other and 24 bounds every intermediate and row sum
    below 2**57. No normalization rounding, float inference or extra table.
    """
    left = a*b.sum(1)[:,None]
    right = b*a.sum(1)[:,None]
    k = (n-1).clip(0,CAP-1)[:,None]
    return 3*left+right,8*left+k*right


def _transform(model,x,raw,route):
    n = _lookup(model,x)
    if model.device=='cuda':
        import torch
        values = six._tensor(raw)
        rows = torch.arange(len(x),device='cuda')
        copied,weight = map(six._tensor,route)
        a,b = values[:,:256],values[:,256:]
        for v in (a,b):
            v[rows,copied] += v.sum(1)*weight//SCALE
        outputs = (a,b,*_blend(a,b,n))
        return n.cpu().numpy(),tuple(v.cpu().numpy() for v in outputs)
    a,b = (reader.boost(*route,v) for v in np.split(raw,2,axis=1))
    return n,(a,b,*_blend(a,b,n))


def _predict(model,history,rules,times):
    x = np.ascontiguousarray(history[:,:12])
    raw = model.scores(x)
    route,ns = base.timed('cpu',reader.select,history,rules)
    times['route'] += ns
    reference = None
    for device,table in model.models.items():
        result,ns = base.timed(device,_transform,table,x,raw,route)
        times[device] += ns
        if reference is not None:
            _check(np.array_equal(reference[0],result[0]) and
                   all(np.array_equal(a,b) for a,b in zip(reference[1],result[1],strict=True)),
                   'CPU and CUDA support and transformed votes')
        else:
            reference = result
    return reference


def _statistics(stage,part,record):
    groups = old._grouping(stage,part,record['files'])
    pairs = {}
    for key,index in [('all',0),('novel',2)]:
        sizes = record['sizes' if index==0 else 'novel_sizes']
        loss = {}
        for name,row in record['methods'].items():
            data = row['documents']
            row[key] = old._pooled(data,sizes,index)
            loss[name] = old._units(data,sizes,groups,index)
            _check(len(loss[name])>=2,'independent pairs')
        pairs[key] = {a+'-'+b:mem._pair(loss[b]-loss[a]) for a,b in PAIRS}
    record['pairs'] = pairs


def _score(stage,part,docs,model,rules,unseen,times):
    traces = {k:sha256() for k in METHODS}
    rows = {k:[] for k in METHODS}
    votes_hash = sha256()
    sizes,novel = [],[]
    histogram = np.zeros(CAP+1,np.int64)
    for raw in docs.values():
        x,y = mem._history(raw)
        accum = {k:[0,0.,0,0.] for k in METHODS}
        sizes.append(len(y))
        novel.append(0)
        for i in range(0,len(x),4096):
            sl = slice(i,i+4096)
            support,outputs = _predict(model,x[sl],rules,times)
            histogram += np.bincount(support,minlength=CAP+1)
            votes_hash.update(support.astype('u1').tobytes())
            # Only the scorer receives the target or 32-byte novelty labels.
            target = y[sl]
            mask = np.fromiter((raw[j-31:j+1] in unseen
                                for j in range(i+256,i+256+len(target))),bool)
            novel[-1] += int(mask.sum())
            for k,votes in zip(METHODS,outputs,strict=True):
                votes_hash.update(votes.astype('<i8',copy=False).tobytes())
                prediction = votes.argmax(1).astype(np.uint8)
                traces[k].update(prediction.tobytes())
                good = prediction==target
                loss = np.log2(votes.sum(1)/votes[np.arange(len(target)),target])
                s = accum[k]
                s[0] += int(good.sum())
                s[1] += float(loss.sum())
                s[2] += int(good[mask].sum())
                s[3] += float(loss[mask].sum())
        for k,counts in accum.items():
            rows[k].append(counts)
    methods = {k:dict(documents=rows[k],prediction_sha256=traces[k].hexdigest()) for k in METHODS}
    record = dict(files=list(docs),sizes=sizes,novel_sizes=novel,methods=methods,
                  support=histogram.tolist(),transformed_sha256=votes_hash.hexdigest())
    _statistics(stage,part,record)
    return record


def _decision(evals):
    def lower(control,part='reports',subset='all'):
        row = evals[part]['pairs'][subset]['adaptive-'+control]
        return row['gain']-2*row['se']
    tests = dict(six=lower('six')>0,twelve=lower('twelve')>0,
                 novel=lower('six',subset='novel')>-.02,transfer=lower('six','transfer')>-.02)
    return dict(**tests,passed=all(tests.values()),beats_fixed=lower('fixed')>0)


def _evidence(evals):
    return base.digest({p:dict(hist=r['support'],stream=r['transformed_sha256'],
                               guesses={k:m['prediction_sha256'] for k,m in r['methods'].items()})
                        for p,r in evals.items()})


def run(stage,seed,ex):
    docs = corpus.training(stage)
    rules = old._readers(stage,seed,ex,docs['original'])
    model = old._fit(ex,'prose',docs['prose'])
    # Mixed files authenticate the old split and reproduce 085 novelty labels only.
    test = corpus.evaluation(stage,docs['mixed'])
    unseen = corpus.novel(docs['mixed'],test)
    times = dict.fromkeys((*ex.backend.devices,'route'),0)
    evals = {k:_score(stage,k,d,model,rules,unseen,times) for k,d in test.items()}
    total = sum(sum(p['sizes']) for p in evals.values())
    return dict(train=ex.records['prose']['train'],test=total,evaluation=evals,
                transform_ns=times,transformed_votes=total*256*len(METHODS),
                evidence_sha256=_evidence(evals),
                decision=_decision(evals) if stage=='full' else None)


def _verify_part(stage,part,d,names):
    sizes,novel = d['sizes'],d['novel_sizes']
    _check(d['files']==names and len(sizes)==len(novel)==len(names) and
           all(type(n)==type(q)==int and 0<=q<=n and n>0 for n,q in zip(sizes,novel))
           and set(d['methods'])==set(METHODS) and set(d['pairs'])=={'all','novel'}
           and len(d['support'])==CAP+1 and sum(d['support'])==sum(sizes)
           and all(type(x)==int and x>=0 for x in d['support'])
           and re.fullmatch('[0-9a-f]{64}',d['transformed_sha256']),'text split')
    groups = old._grouping(stage,part,names)
    for row in d['methods'].values():
        _check(re.fullmatch('[0-9a-f]{64}',row['prediction_sha256']) and
               len(row['documents'])==len(names),'method trace')
        for (hits,bits,nh,nb),n,q in zip(row['documents'],sizes,novel,strict=True):
            _check(type(hits)==type(nh)==int and 0<=nh<=q and 0<=hits-nh<=n-q and
                   0<=nb<=64*q and nb<=bits<=64*n and (n!=q or bits==nb),'document counts')
    for key,ns,j in [('all',sizes,0),('novel',novel,2)]:
        loss = {}
        for name,row in d['methods'].items():
            data = row['documents']
            pooled = row[key]
            _check(pooled['n']==sum(ns)>0 and pooled['correct']==sum(v[j] for v in data),
                   'pooled totals')
            _close(pooled['bits'],sum(v[j+1] for v in data)/sum(ns))
            loss[name] = old._units(data,ns,groups,j)
            _check(len(loss[name])>=2,'paired units')
        pairs = d['pairs'][key]
        _check(set(pairs)=={a+'-'+b for a,b in PAIRS},'control pairs')
        for a,b in PAIRS:
            _pair(pairs[a+'-'+b],loss[b]-loss[a])


def verify(stage,seed,r,models,selection):
    evals = r['evaluation']
    _check(not selection and set(models)=={'reader','reader4','prose'} and
           set(evals)==set(corpus.SETS) and r['evidence_sha256']==_evidence(evals),
           'language evidence')
    m = models['prose']
    layout = m['model']
    times = r['transform_ns']
    _check(set(times)=={'route',*m['predict_ns']} and
           all(type(ns)==int and ns>0 for ns in times.values()),'confidence timing')
    names = corpus.filenames(stage)
    for part,d in evals.items():
        _verify_part(stage,part,d,names[part])
    n = sum(sum(p['sizes']) for p in evals.values())
    _check(0<r['train']==m['train'] and r['test']==n==m['score_rows']
           and r['transformed_votes']==n*256*len(METHODS)
           and m['vote_entries']==n*512 and layout['classes']==512
           and layout['columns']==layout['tables']==12
           and layout['alphabet']==layout['classes_per_depth']==256
           and layout['parameter_bytes']==2160+10*layout['entries']
           and layout['six_bytes']==2112+10*layout['six_entries']
           and m['stored_bytes']==layout['parameter_bytes']+24
           and m['six_stored_bytes']==layout['six_bytes']+12
           and 0<layout['six_entries']<layout['entries']
           and 0<layout['six_rows']<layout['rows']<=layout['entries'],'prose layout')
    for key,mult in [('reader',256),('reader4',1024)]:
        rec = models[key]
        _check((rec['train'],rec['score_rows'],rec['vote_entries'])==
               (old.SAMPLES[stage]*mult,4096,8192) and rec['model']['classes']==2 and
               rec['input_columns']==list(range(12)),'reader layout')
    if stage=='full':
        for key,pin in [('reader',old.prior.PIN['reader']),('reader4',old.PIN4),('prose',PROSE)]:
            _check((models[key]['model']['sha256'],models[key]['votes_sha256'])==pin,'085 tables')
        _check(m['train']==4273992 and
               [(sum(evals[k]['sizes']),sum(evals[k]['novel_sizes'])) for k in corpus.SETS]
               ==[(206579,191584),(149109,148058)],'085 splits')
        for part,pins in PINS.items():
            for method,(digest,bits) in zip(('six','twelve'),pins,strict=True):
                row = evals[part]['methods'][method]
                _check(row['prediction_sha256']==digest,'085 replay')
                _close(row['all']['bits'],bits)
    _check(r['decision']==(_decision(evals) if stage=='full' else None),'language decision')
