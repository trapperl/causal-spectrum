"""085. Separate corpus growth, exact context length and free generation."""
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

import expand_corpus as corpus
import expand_sample as sample
import expand_tables as tables
import frontier_confidence as prior
import next_memory as mem
import shared_run as base
from shared_audit import _check, _close, _pair


SAMPLES = dict(smoke=1024,pilot=2048,full=16384)
METHODS = ('six','twelve','six_read','twelve_read')
NAMES = tuple(k+'_'+v for k in corpus.LEVELS for v in METHODS)
PAIRS = (
    ('prose_six_read','original_six_read'), ('prose_twelve_read','prose_six_read'),
    ('prose_twelve_read','original_six_read'), ('original_twelve_read','original_six_read'),
    ('mixed_twelve_read','prose_twelve_read'), ('mixed_twelve_read','mixed_six_read'),
    ('mixed_six_read','prose_six_read'), ('prose_twelve','prose_six'),
    ('prose_six_read','prose_six'), ('prose_twelve_read','prose_twelve'))
PIN4 = ('6faff089327029b6b6b9800cb16731148a674640564f6f732b61becd605c2666',
        '23e979dd24305b36fd6f536710f0aa4327a6072d6d5d69675efa8d3cbad9fd5b')
TRANSFER = {'original_six':('d1ceb78db7b7f1752b6cadb3531ba31cea0fe739a63c7f9fe4be6413d092e89f',1.9109972680163452),
            'original_six_read':('2b913fc8082001dadb3d77f971505e36b99548b866d6ce927b026fabac1f488f',1.8546469180963503)}


def _readers(stage,seed,ex,docs):
    # Preserve both samples used by 083. The 4x table picks the address.
    # The 1x table keeps the confidence bonus identical at each scale.
    n = SAMPLES[stage]
    one,four = (17900000,18300000) if stage=='full' else (seed,seed)
    size = sum(len(b)-256 for b in docs)
    ids = prior._ids(size,n,one,four)
    x = np.empty((len(ids),256),np.uint8)
    y = np.empty(len(ids),np.uint8)
    start = 0
    for raw in docs:
        history,targets = mem._history(raw)
        mask = (ids>=start)&(ids<start+len(targets))
        where = ids[mask]-start
        x[mask],y[mask] = history[where],targets[where]
        start += len(targets)
    keys = mem._patterns(x)
    copy = (x==y[:,None]).astype(np.uint8)
    lookups = []
    for name,count in [('reader',n),('reader4',4*n)]:
        model = ex.fit(name,mem._expand(keys[:count]),copy[:count].ravel(),
                       [tuple(range(12))],2)
        scores = model.scores(mem._expand(np.arange(4096)))[:,1].copy()
        scores.setflags(write=False)
        lookups.append(scores)
        del model
    return tuple(lookups)


def _fit(ex,name,docs):
    history = [mem._history(raw) for raw in docs]
    x = np.concatenate([w[:,:12] for w,_ in history])
    y = np.concatenate([v for _,v in history])
    models = {}
    rec = dict(train=len(y),score_rows=0,vote_entries=0,fit_ns={},predict_ns={})
    for device in ex.backend.devices:
        model,ns = base.timed(device,tables.fit,x,y,device)
        layout = model.describe()
        _check(not models or layout==rec['model'],'CPU and CUDA nested tables')
        rec.update(model=layout,stored_bytes=layout['parameter_bytes']+24,
                   six_stored_bytes=layout['six_bytes']+12)
        rec['fit_ns'][device],rec['predict_ns'][device] = ns,0
        models[device] = model
        base.host_peak()
    ex.records[name] = rec
    return base.Checked(models,rec)


def _predict(model,q,route):
    raw = model.scores(np.ascontiguousarray(q[:,:12]))
    a,b = raw[:,:256],raw[:,256:]
    start = perf_counter_ns()
    predictions = dict(six=a,twelve=b,six_read=sample.boost(*route,a),
                       twelve_read=sample.boost(*route,b))
    return predictions,perf_counter_ns()-start


def _scores(model,docs,unseen,routes):
    traces = {k:sha256() for k in METHODS}
    rows = {k:[] for k in METHODS}
    ns = 0
    for raw,route in zip(docs.values(),routes,strict=True):
        history,y = mem._history(raw)
        fresh = np.fromiter((raw[i-31:i+1] in unseen for i in range(256,len(raw))),
                            dtype=bool,count=len(history))
        results = {k:[0,0.,0,0.] for k in METHODS}
        for start in range(0,len(history),4096):
            section = slice(start,start+4096)
            preds,cost = _predict(model,history[section],[v[section] for v in route])
            ns += cost
            target,mask = y[section],fresh[section]
            for k,votes in preds.items():
                guess = votes.argmax(1).astype(np.uint8)
                traces[k].update(guess.tobytes())
                bits = np.log2(votes.sum(1)/votes[np.arange(len(target)),target])
                good = guess==target
                sums = results[k]
                sums[0] += int(good.sum())
                sums[1] += float(bits.sum())
                sums[2] += int(good[mask].sum())
                sums[3] += float(bits[mask].sum())
        for k,sums in results.items():
            rows[k].append(sums)
    return {k:dict(prediction_sha256=traces[k].hexdigest(),documents=rows[k])
            for k in METHODS},ns


def _pooled(documents,sizes,j):
    n = sum(sizes)
    return dict(correct=sum(v[j] for v in documents),n=n,
                bits=sum(v[j+1] for v in documents)/n if n else None)


def _units(rows,ns,groups,index):
    # Each file counts equally within topic. A held-out report is its own unit.
    loss = []
    for group in groups:
        values = [rows[i][index+1]/ns[i] for i in group if ns[i]]
        if values:
            loss.append(sum(values)/len(values))
    return np.asarray(loss)


def _grouping(stage,kind,files):
    if kind=='transfer' and stage=='full':
        return prior._groups(files,True)
    return [[i] for i in range(len(files))]


def _summarize(stage,kind,docs,models,rules,unseen):
    files = list(docs)
    groups = _grouping(stage,kind,files)
    sizes = [len(d)-256 for d in docs.values()]
    novel = [sum(d[i-31:i+1] in unseen for i in range(256,len(d))) for d in docs.values()]
    methods = {}
    begin = perf_counter_ns()
    routes = []
    for d in docs.values():
        q = mem._history(d)[0]
        chunks = [sample.select(q[i:i+4096],rules) for i in range(0,len(q),4096)]
        routes.append(tuple(map(np.concatenate,zip(*chunks))))
    time = perf_counter_ns()-begin
    for level,model in models.items():
        rows,ns = _scores(model,docs,unseen,routes)
        time += ns
        for key,row in rows.items():
            methods[level+'_'+key] = row
    pairs = {}
    for key,counts,index in [('all',sizes,0),('novel',novel,2)]:
        losses = {}
        for name,record in methods.items():
            data = record['documents']
            record[key] = _pooled(data,counts,index)
            losses[name] = _units(data,counts,groups,index)
        _check(len(next(iter(losses.values())))>=2,'paired sample count')
        pairs[key] = {a+'-'+b:mem._pair(losses[b]-losses[a]) for a,b in PAIRS}
    return dict(files=files,sizes=sizes,novel_sizes=novel,methods=methods,pairs=pairs),time


def _decision(data):
    def contrast(kind,key,subset='all'):
        return data[kind]['pairs'][subset][key]
    def gain(d):
        return d['gain']>2*d['se']
    data_gain = gain(contrast('reports','prose_six_read-original_six_read'))
    capacity = gain(contrast('reports','prose_twelve_read-prose_six_read'))
    key = 'prose_twelve_read-original_six_read'
    combined = gain(contrast('reports',key))
    unseen = gain(contrast('reports',key,'novel'))
    d = contrast('transfer',key)
    transfer = d['gain']-2*d['se']>-.02
    tests = dict(data=data_gain,capacity=capacity,combined=combined,novel=unseen,transfer=transfer)
    return dict(**tests,passed=all(tests.values()),
                code=gain(contrast('reports','mixed_twelve_read-prose_twelve_read')))


def _evidence(r):
    return base.digest(dict(text={part:{k:v['prediction_sha256'] for k,v in d['methods'].items()}
                                  for part,d in r['evaluation'].items()},
                            generated={k:sample.fingerprint(v) for k,v in r['generation'].items()}))


def run(stage,seed,ex):
    docs = corpus.training(stage)
    rules = _readers(stage,seed,ex,docs['original'])
    models = {name:_fit(ex,name,train) for name,train in docs.items()}
    # The only model state after this point is fixed. No evaluation document has been read.
    test = corpus.evaluation(stage,docs['mixed'])
    unseen = corpus.novel(docs['mixed'],test)
    evaluation,ns = {},0
    for part,tests in test.items():
        evaluation[part],cost = _summarize(stage,part,tests,models,rules,unseen)
        ns += cost
    generation = {k:sample.run(stage,seed,m.models['cpu'],rules,docs[k]) for k,m in models.items()}
    result = dict(train=ex.records['mixed']['train'],
                  test=sum(sum(d['sizes']) for d in evaluation.values()),
                  evaluation=evaluation,route_ns=ns,generation=generation,
                  decision=_decision(evaluation) if stage=='full' else None)
    result['evidence_sha256'] = _evidence(result)
    return result


def _verify_split(stage,kind,part,files):
    sizes,novel = part['sizes'],part['novel_sizes']
    methods = part['methods']
    _check(part['files']==files and len(files)==len(sizes)==len(novel) and
           all(isinstance(n,int) and isinstance(q,int) and 0<=q<=n and n>0
               for n,q in zip(sizes,novel)) and set(methods)==set(NAMES),'text split')
    groups = _grouping(stage,kind,files)
    for name,row in methods.items():
        data = row['documents']
        _check(len(row['prediction_sha256'])==64 and len(data)==len(files),'text method')
        for (correct,loss,nc,nl),n,q in zip(data,sizes,novel,strict=True):
            _check(isinstance(correct,int) and isinstance(nc,int) and 0<=nc<=q and
                   0<=correct-nc<=n-q and 0<=nl<=loss<=64*n and
                   (q>0 or nl==0),'per-file results')
    for key,counts,index in [('all',sizes,0),('novel',novel,2)]:
        losses = {}
        for name,row in methods.items():
            data = row['documents']
            total = row[key]
            _check(total['n']==sum(counts)>0 and total['correct']==sum(v[index] for v in data),
                   'pooled counts')
            _close(total['bits'],sum(v[index+1] for v in data)/sum(counts))
            losses[name] = _units(data,counts,groups,index)
        pairs = part['pairs'][key]
        _check(set(pairs)=={a+'-'+b for a,b in PAIRS},'paired controls')
        for a,b in PAIRS:
            _pair(pairs[a+'-'+b],losses[b]-losses[a])


def verify(stage,seed,result,models,selection):
    r = result
    _check(not selection and r['evidence_sha256']==_evidence(r) and r['route_ns']>0 and
           set(r['generation'])==set(corpus.LEVELS) and set(r['evaluation'])==set(corpus.SETS)
           and set(models)=={'reader','reader4',*corpus.LEVELS},'language record')
    files = corpus.filenames(stage)
    evals = r['evaluation']
    for part in corpus.SETS:
        _verify_split(stage,part,evals[part],files[part])
    _check(r['test']==sum(sum(p['sizes']) for p in evals.values()),'evaluation size')
    for name,rows in [('reader',256),('reader4',1024)]:
        m = models[name]
        _check((m['train'],m['score_rows'],m['vote_entries'])==(SAMPLES[stage]*rows,4096,8192)
               and m['model']['classes']==2 and m['input_columns']==list(range(12)),'reader')
    sizes = []
    for name,docs in zip(corpus.LEVELS,corpus.SIZES[stage][:3],strict=True):
        m = models[name]
        layout = m['model']
        _check(m['score_rows']==r['test'] and m['vote_entries']==512*r['test'] and
               layout['columns']==layout['tables']==12 and layout['classes']==512 and
               layout['classes_per_depth']==layout['alphabet']==256 and
               layout['parameter_bytes']==2160+10*layout['entries'] and
               layout['six_bytes']==2112+10*layout['six_entries'] and
               m['stored_bytes']==layout['parameter_bytes']+24 and
               m['six_stored_bytes']==layout['six_bytes']+12 and
               0<layout['six_rows']<layout['rows']<=layout['entries'] and
               0<layout['six_entries']<layout['entries'],'dual-depth storage')
        gen = r['generation'][name]
        sample.verify(stage,seed,gen)
        _check(gen['train_files']==docs and gen['train_bytes']==m['train']+256*docs,'sample split')
        sizes.append(m['train'])
    _check(0<sizes[0]<sizes[1]<sizes[2]==r['train'],'nested profiles')
    if stage=='full':
        _check(sizes==[3567005,4273992,11117213] and
               [sum(evals[k]['sizes']) for k in corpus.SETS]==[206579,149109],'full sizes')
        _check(models['original']['model']['six_sha256']==mem.MODEL077,'077 replay')
        for key,pin in [('reader',prior.PIN['reader']),('reader4',PIN4)]:
            _check((models[key]['model']['sha256'],models[key]['votes_sha256'])==pin,
                   '083 address tables')
        for name,(digest,bits) in TRANSFER.items():
            entry = evals['transfer']['methods'][name]
            _check(entry['prediction_sha256']==digest,'083 predictions')
            _close(entry['all']['bits'],bits)
    _check(r['decision']==(_decision(evals) if stage=='full' else None),'language decision')
