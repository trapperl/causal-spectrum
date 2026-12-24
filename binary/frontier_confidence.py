"""083. Compare reliability-adjusted retrieval with 079 at fixed and quadruple support."""
from base64 import b64decode, b64encode
from hashlib import sha1, sha256
from math import isqrt
from pathlib import Path
from time import perf_counter_ns

import numpy as np

import next_memory as old
import scale_text as corpus
import shared_run as base
from shared_audit import _check, _close, _pair as check_pair


# All plain Markdown directly in jepa/ at the results commit of 079–082.
# Pinned by size and Git blob ID. These are evaluation documents only.
FRESH = {"ACTIVE.md":[12435,"b8c4f2b092544fe378a495b29b1dac9d904732ca"],
         "ACTIVE_PROTOCOL.md":[4353,"dc3520a965a813912abdb64faba23b6b3e4f5809"],
         "ASSOCIATION.md":[10864,"7b9c317006308135c6d1b3254f24387701e57853"],
         "ASSOC_PROTOCOL.md":[3829,"a060690ce8e0cbfe7684040c45d66dc6faf541fd"],
         "COUNTS.md":[8595,"08d6c1e0f8f2e96c3f1a5986d4a1fd58f96517db"],
         "COUNT_PROTOCOL.md":[3330,"d6d50dc0de04d9e293fd68543926b8953284e590"],
         "CURRICULUM.md":[8085,"9fe72ce2c78b4f3a826d1f3429a64deba9580ae5"],
         "CURRICULUM_PROTOCOL.md":[3194,"0a4e827acb5463e30a5272df6ebb28ffbadf7585"],
         "DISCOVERY.md":[9768,"5fd3280350995325bdb539a07df2989959b7ffaf"],
         "DISCOVERY_PROTOCOL.md":[3234,"c22d46318fe39219c5d62537278ff1555fc164d0"],
         "MEMORY.md":[11779,"52be6a50be5b7701299644b3020a213248366252"],
         "MEMORY_PROTOCOL.md":[4513,"a465b19e45c1c98d5fa18cec642537dd5073ec9a"],
         "MOTION.md":[10754,"c104275f198b93e2ba2eee6d767efea45a73b72d"],
         "MOTION_PROTOCOL.md":[8051,"44bcd581676ce93160ce14807d7bf69cad74bddf"],
         "PROTOCOL.md":[2944,"8d3b995756217dbf4383824eb2242b74d705e843"],
         "README.md":[8850,"389953a187d68dd8f09d7a6d677d43d65a4a4fed"],
         "RELAY.md":[10438,"9ed42d5a312019d1ab223b9dc8f5b614ab7505b3"],
         "RELAY_PROTOCOL.md":[3275,"ecadeda25b32b2943cde7b80030c56bd6267b78b"],
         "SEPARATION.md":[9377,"fa65364f839c55f3dc59762c4088bcbf0d841101"],
         "SEPARATION_PROTOCOL.md":[3731,"9f8180639532ca62a328c5c50489e027bd6178aa"],
         "STOPPING.md":[9736,"d92c73861be78885ac9c56d3513d4b2743e13a11"],
         "STOP_PROTOCOL.md":[3606,"5c24ddb2f5ab748572e2f41eaae6e74ee826d45f"]}
SOURCE = Path(__file__).resolve().parents[1]/'jepa'
SCALE = 65536
PATTERNS = 4096
LENGTHS = np.array([(i^(i+1)).bit_length()-1 for i in range(PATTERNS)],np.uint8)
SEED079 = 17900000
SIZES = {'smoke': (1024,256), 'pilot': (2048,512), 'full': (16384,4096)}
READERS = ('read','wilson','exact','suffix','read4','wilson4')
KEEPERS = ('keep','safe_keep','recent','random')
METHODS = ('base',)+READERS+KEEPERS
PAIRS = (('read','base'), ('wilson','read'), ('wilson','base'), ('wilson','exact'),
         ('wilson','suffix'), ('read4','read'), ('wilson4','read4'), ('wilson4','wilson'),
         ('safe_keep','keep'), ('safe_keep','recent'), ('safe_keep','random'))
PIN = {  # 079 training tables and unexpanded active votes
    'base': (old.MODEL077,old.VOTES077),
    'reader': ('f6cff6fd4cca44c4453a433fa35b1eb709e6203ab1cdf7e15170d98e40baf126',
               'e245bbade8d91c2ede341618b1af4ad4c462d5c2668738b900447612faa6aa78'),
    'writer': ('23db4db9dd4a3ec98fe30eb7846d8893683ba47744968c37159b5a7af7c54783',
               '30b9389c2c92c2da557c8933caf38c91c01598a8a42a01bedd61b30d1340a158')}
REPLAY = {
    'read': ('c82b52d7b3fec53800eaf018527950b4c68b44fb2da0a9d5e8b3c8ad618ec594',1.813062487812472),
    'suffix': ('8a8743084880ed36d19c85e00176b0bfbacbceba3771699ac5dcc42133ff9f95',1.812297248879617),
    'keep': ('a92032eb0eb5a2d53b04ed7d20e3c30652a2722f35b344e9e413398b81efd05e',1.8400453777401422),
    'recent': ('dcd4530c0d3ec8024c480826c7b39313bb75c19e0f7cb366640153e444289407',1.816488154052105)}


def lower(h, n):
    """Floor of 65536 times the Wilson lower score at z=2. Python wide integers."""
    h, n = int(h), int(n)
    _check(0 <= h <= n, 'binomial counts')
    if n == 0:
        return 0
    # ceil(2*SCALE*sqrt(1+h*(n-h)/n)), including exact squares.
    root = isqrt((4*SCALE*SCALE*(n+h*(n-h))-1)//n)+1
    return ((h+2)*SCALE-root)//(n+4)


def _bins(key, y, size):
    bins = np.bincount(key.astype(np.int64).ravel()*2 + y.ravel(),
                       minlength=size*2).reshape(size,2)
    n = bins.sum(1)
    h = bins[:,1]
    legacy = SCALE*h//(n+2)
    rank = np.fromiter((lower(a,b) for a,b in zip(h,n)),np.int64,count=size)
    return legacy, rank, bins


def _ids(n, count, fit_seed, seed):
    # Preserve the original 079 sample as the exact first quarter.
    first = np.random.default_rng([fit_seed,79001]).choice(n,count,replace=False)
    rest = np.ones(n,bool)
    rest[first] = False
    more = np.random.default_rng([seed,83001]).choice(np.flatnonzero(rest),3*count,replace=False)
    return np.concatenate((first,more))


def _train(stage, seed, ex, docs):
    count = SIZES[stage][0]
    fit_seed = SEED079 if stage=='full' else seed
    history = [old._history(d) for d in docs]
    x = np.concatenate([a[:,:6] for a,_ in history])
    y = np.concatenate([b for _,b in history])
    model = corpus._sparse(ex,'base',x,y)
    ids = _ids(len(y),count,fit_seed,seed)
    sample = np.empty((len(ids),256),np.uint8)
    start = 0
    for win,_ in history:
        mask = (ids>=start)&(ids<start+len(win))
        sample[mask] = win[ids[mask]-start]
        start += len(win)
    _check(start==len(y) and np.array_equal(sample[:,:6],x[ids]), 'sample history')
    bits = old._patterns(sample)
    target = (sample==y[ids,None]).astype(np.uint8)
    rules, evidence = {}, {}
    for name, rows in [('reader',count),('reader4',4*count)]:
        truth = target[:rows].ravel()
        fit = ex.fit(name,old._expand(bits[:rows]),truth,[tuple(range(12))],2)
        votes = fit.scores(old._expand(np.arange(PATTERNS)))[:,1].copy()
        unit, rank, bins = _bins(bits[:rows],truth,PATTERNS)
        prior = 1+SCALE*int(truth.sum())//len(truth)
        _check(np.array_equal(votes,prior+1024*unit), 'reader reconstruction')
        rules[name] = (votes,rank)
        evidence[name] = dict(nonempty=int((bins.sum(1)>0).sum()),
                              count_sha256=sha256(bins.astype('<i8').tobytes()).hexdigest(),
                              patterns={str(k):[int(bins[k,1]),int(bins[k].sum()),
                                                int(unit[k]),int(rank[k])] for k in (2111,4095)})
    # Reproduce both old writer groups before adjusting each group's rank.
    tags = np.concatenate([old._repeat(d) for d in docs])
    fit = ex.fit('writer',np.column_stack((x[:,0],y)),tags,[(1,),(0,1)],256)
    keys = np.arange(65536)
    votes = fit.scores(np.column_stack((keys//256,keys%256)).astype(np.uint8))[:,1].copy()
    single, lower1, _ = _bins(y,tags,256)
    two, lower2, _ = _bins(x[:,0].astype(np.int64)*256+y,tags,65536)
    prior = 1+SCALE*int(tags.sum())//len(tags)
    _check(np.array_equal(votes,prior+single[keys%256]+2*two),'writer reconstruction')
    rules['writer'] = (votes,lower1[keys%256]+2*lower2)
    rules['random'] = np.sort(np.random.default_rng([fit_seed,79003]).choice(256,128,replace=False))
    for name in ('reader','reader4','writer'):
        for a in rules[name]:
            a.setflags(write=False)
    return model,rules,evidence,len(y)


def _positions(keys, rules):
    ordinary, adjusted = rules['reader']
    large, large_adjusted = rules['reader4']
    s = ordinary[keys]
    best = s.argmax(1)
    exact = keys==4095
    # LENGTHS counts contiguous low-order ones, capped at twelve.
    return s, dict(read=best, wilson=adjusted[keys].argmax(1),
                   exact=np.where(exact.any(1),exact.argmax(1),best),
                   suffix=LENGTHS[keys].argmax(1), read4=large[keys].argmax(1),
                   wilson4=large_adjusted[keys].argmax(1))


def _route(q,rules):
    strength, indices = _positions(old._patterns(q),rules)
    keys = q.astype(np.int64)
    keys[:,:-1] += keys[:,1:]*256
    for name, table in zip(('keep','safe_keep'),rules['writer']):
        priority = table[keys]
        priority[:,-1] = -1
        selected = np.argsort(-priority,axis=1,kind='stable')[:,:128]
        mask = np.zeros_like(q,bool)
        np.put_along_axis(mask,selected,True,axis=1)
        indices[name] = np.where(mask,strength,-1).argmax(1)
    indices['recent'] = strength[:,:128].argmax(1)
    ids = rules['random']
    indices['random'] = ids[strength[:,ids].argmax(1)]
    return strength,indices


def _answers(q,scores,rules):
    """Hold the original 079 boost fixed across all reader address comparisons."""
    strength,indices = _route(q,rules)
    row = np.arange(len(q))
    winner = scores.argmax(1)
    mass = scores.sum(1)
    out = dict(base=(winner.astype(np.uint8),winner,np.zeros_like(mass),mass))
    for name,addr in indices.items():
        ref = indices['read'] if name in READERS else addr
        rate = np.minimum(strength[row,ref]>>10,65536)
        bonus = mass*(np.maximum(0,rate-16384)*4//3)//65536
        value = q[row,addr]
        a,b = scores[row,value]+bonus,scores[row,winner]
        take = (a>b)|((a==b)&(value<winner))
        out[name] = (np.where(take,value,winner).astype(np.uint8),value,bonus,mass+bonus)
    return out,indices


def _comparison(d):
    return old._pair(np.asarray(d,dtype=float))


def _groups(files, fresh):
    # Pair a JEPA report with its corresponding protocol to avoid counting them twice.
    labels = files
    if fresh:
        aliases = dict(ASSOC='ASSOCIATION',COUNT='COUNTS',STOP='STOPPING',
                       PROTOCOL='README')
        stems = [f.removesuffix('.md').removesuffix('_PROTOCOL') for f in files]
        labels = [aliases.get(x,x) for x in stems]
    return [np.flatnonzero(np.asarray(labels)==v) for v in dict.fromkeys(labels)]


def _text(model,rules,docs,fresh):
    sha = {m:sha256() for m in METHODS}
    data = {m:[] for m in METHODS}
    sizes, route_ns = [],0
    for raw in docs.values():
        x,truth = old._history(raw)
        sizes.append(len(x))
        sums = {m:[0,0.,0] for m in METHODS}
        for i in range(0,len(x),4096):
            q = x[i:i+4096]
            scores = model.scores(np.ascontiguousarray(q[:,:6]))
            start = perf_counter_ns()
            preds,idx = _answers(q,scores,rules)
            route_ns += perf_counter_ns()-start
            y = truth[i:i+len(q)]
            hits = scores[np.arange(len(q)),y]
            for m,(pred,value,bonus,total) in preds.items():
                sha[m].update(pred.tobytes())
                sums[m][0] += int((pred==y).sum())
                sums[m][1] += float(np.log2(total/(hits+bonus*(value==y))).sum())
                if m!='base':
                    sums[m][2] += int((idx[m]!=idx['read']).sum())
        for m,(correct,loss,changed) in sums.items():
            data[m].append([correct,loss/len(x),changed])
    groups = _groups(list(docs),fresh)
    def losses(m):
        return np.array([np.mean([data[m][i][1] for i in g]) for g in groups])
    methods = {m:dict(documents=data[m],prediction_sha256=sha[m].hexdigest(),
                      accuracy=sum(x[0] for x in data[m])/sum(sizes),
                      bits=float(np.average([x[1] for x in data[m]],weights=sizes))) for m in METHODS}
    paired = {a+'-'+b:_comparison(losses(b)-losses(a)) for a,b in PAIRS}
    return dict(files=list(docs),sizes=sizes,methods=methods,paired=paired),route_ns


def _probe(seed,n,rules,noisy=False):
    x,values,lags = old._challenge(seed,n)
    if noisy:
        # Change exactly one letter of each query, independently of its address and answer.
        # The added symbol is absent from every six-letter key.
        rng = np.random.default_rng([seed,83002])
        x[np.arange(len(x)),rng.integers(6,12,len(x))] = ord('?')
    _,indices = _positions(old._patterns(x),rules)
    out = {}
    for k,idx in indices.items():
        yes = (idx+1==lags.ravel()).reshape(n,2)
        _check(np.array_equal(yes,x[np.arange(len(x)),idx].reshape(n,2)==values),'retrieval')
        out[k] = b64encode(np.packbits(yes.ravel(),bitorder='little')).decode('ascii')
    return out


def _probe_stats(probe,n):
    good = {}
    for name in READERS:
        a = np.frombuffer(b64decode(probe[name],validate=True),np.uint8)
        good[name] = np.unpackbits(a,bitorder='little').reshape(n,2).all(1).astype(int)
    return dict(both={k:int(v.sum()) for k,v in good.items()},
                paired={a+'-'+b:_comparison(good[a]-good[b]) for a,b in PAIRS
                        if a in READERS and b in READERS})


def _new_docs():
    docs = {}
    _check(not SOURCE.is_symlink(),'linked root')
    for name,(n,blob) in FRESH.items():
        path = SOURCE/name
        _check(not path.is_symlink() and path.is_file() and path.stat().st_size==n,'new file')
        buf = path.read_bytes()
        _check(sha1(b'blob '+str(n).encode()+b'\0'+buf).hexdigest()==blob,'new text blob')
        docs[name] = buf
    return docs


def _decision(text,probes,n):
    def supported(row):
        return row['gain'] > 2*row['se']
    fresh = text['new']['paired']
    clean, noisy = probes['clean']['stats'],probes['masked']['stats']
    d = noisy['paired']['wilson-read']
    exact = clean['both']['wilson'] >= .99*n and supported(clean['paired']['wilson-read'])
    robust = d['gain']-2*d['se'] > -.02
    language = supported(fresh['wilson-read']) and supported(fresh['wilson-base'])
    retention = all(supported(fresh['safe_keep-'+b]) for b in ('keep','recent','random'))
    return dict(recall=exact, masked=robust, language=language,
                passed=exact and robust and language, retention=retention,
                beats_suffix=supported(fresh['wilson-suffix']),
                scale=supported(fresh['wilson4-wilson']))


def _digest(r):
    predictions = {k:{m:z['prediction_sha256'] for m,z in part['methods'].items()}
                   for k,part in r['text'].items()}
    return base.digest(dict(readers=r['readers'],predictions=predictions,
                            prefix=r['prefix_votes_sha256'],
                            probes={k:p['masks'] for k,p in r['probes'].items()}))


def run(stage,seed,ex):
    full = stage=='full'
    manifest,extra,plan = corpus._plan(stage)
    def load(i,names):
        return corpus._extra(extra,names) if i and extra else old.text._read(manifest,names)
    train = [v for i,(paths,_) in enumerate(plan) for v in load(i,paths).values()]
    model,rules,evidence,total = _train(stage,seed,ex,train)
    # Only now open evaluation documents. Smoke and pilot split old training-pool files.
    prior = load(0,plan[0][1])
    second = load(1,plan[1][1])
    if full:
        prior.update(second)
        second = _new_docs()
    docs = train+list(prior.values())+list(second.values())
    _check(len({sha256(d).digest() for d in docs})==len(docs),'file overlap')
    previous,t1 = _text(model,rules,prior,False)
    prefix = ex.records['base']['votes_sha256']
    fresh,t2 = _text(model,rules,second,full)
    text = dict(previous=previous,new=fresh)
    n = SIZES[stage][1]
    probes = {}
    for name in ('replay','clean','masked'):
        qseed = (SEED079 if full else seed+1) if name=='replay' else seed
        masks = _probe(qseed,n,rules,name=='masked')
        probes[name] = dict(masks=masks,stats=_probe_stats(masks,n))
    r = dict(train=total,test=sum(sum(v['sizes']) for v in text.values()),text=text,
             readers=evidence,probes=probes,prefix_votes_sha256=prefix,route_ns=t1+t2,
             probe_pairs=n,decision=_decision(text,probes,n) if full else None)
    r['evidence_sha256'] = _digest(r)
    return r


def _verify_text(part,files,fresh):
    ns = part['sizes']
    methods = part['methods']
    _check(part['files']==files and len(ns)==len(files) and min(ns)>0 and
           methods.keys()==set(METHODS),'text split')
    if fresh:
        _check(ns==[FRESH[f][0]-256 for f in files],'new lengths')
    groups = _groups(files,fresh)
    losses = {}
    for m,method in methods.items():
        data = method['documents']
        _check(len(method['prediction_sha256'])==64 and len(data)==len(ns) and
               all(0<=c<=n and 0<=changed<=n and 0<=loss<64
                   for (c,loss,changed),n in zip(data,ns,strict=True)), 'file scores')
        _close(method['accuracy'],sum(c for c,_,_ in data)/sum(ns))
        _close(method['bits'],sum(x[1]*n for x,n in zip(data,ns))/sum(ns))
        losses[m] = np.array([sum(data[i][1] for i in g)/len(g) for g in groups])
    _check(part['paired'].keys()=={a+'-'+b for a,b in PAIRS},'comparisons')
    for a,b in PAIRS:
        check_pair(part['paired'][a+'-'+b],losses[b]-losses[a])


def verify(stage,seed,result,models,selection):
    r = result
    full = stage=='full'
    count,n = SIZES[stage]
    _,_,plan = corpus._plan(stage)
    previous = plan[0][1]+plan[1][1] if full else plan[0][1]
    fresh = list(FRESH) if full else plan[1][1]
    _check(not selection and r['route_ns']>0 and r['probe_pairs']==n and
           r['text'].keys()=={'previous','new'} and
           r['test']==sum(sum(v['sizes']) for v in r['text'].values()) and
           r['evidence_sha256']==_digest(r),'study structure')
    _verify_text(r['text']['previous'],previous,False)
    _verify_text(r['text']['new'],fresh,full)
    expected = dict(base=(r['train'],r['test'],256),writer=(r['train'],65536,2),
                    reader=(count*256,4096,2),reader4=(count*1024,4096,2))
    _check(models.keys()==expected.keys(),'models')
    for k,(rows,queries,c) in expected.items():
        m = models[k]
        _check((m['train'],m['score_rows'],m['vote_entries'],m['model']['classes'])==
               (rows,queries,c*queries,c),'table size')
    for name in ('reader','reader4'):
        e = r['readers'][name]
        _check(e['nonempty']==models[name]['model']['rows'] and
               e['patterns'].keys()=={'2111','4095'},'reader keys')
        for h,s,unit,rank in e['patterns'].values():
            _check(unit==SCALE*h//(s+2) and rank==lower(h,s),'confidence math')
    _check(r['probes'].keys()=={'replay','clean','masked'},'challenge types')
    for v in r['probes'].values():
        _check(v['masks'].keys()==set(READERS) and
               v['stats']==_probe_stats(v['masks'],n),'probe results')
    if full:
        _check(r['train']==3567005 and r['test']==312962 and
               sum(r['text']['previous']['sizes'])==163853,'fixed profiles')
        for k,(model,votes) in PIN.items():
            observed = r['prefix_votes_sha256'] if k=='base' else models[k]['votes_sha256']
            _check(models[k]['model']['sha256']==model and observed==votes,'079 tables')
        for k,(pred,bits) in REPLAY.items():
            row = r['text']['previous']['methods'][k]
            _check(row['prediction_sha256']==pred,'079 predictions')
            _close(row['bits'],bits)
        p = r['readers']['reader']['patterns']
        both = r['probes']['replay']['stats']['both']
        _check(p['2111'][:2]==[13,14] and p['4095'][:2]==[266,326] and
               both['read']==3961 and both['suffix']==4096,'079 diagnostic')
    _check(r['decision']==(_decision(r['text'],r['probes'],n) if full else None),'decision')
