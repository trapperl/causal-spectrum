"""079. Learn which bytes to copy and which addresses to keep from a 256-byte window."""
from base64 import b64encode, b64decode
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

import lag_text as text
import scale_text as corpus
from shared_audit import _check, _close, _pair as _pair_check


WINDOW, DEPTH, KEEP = 256, 12, 128
# Number of sampled training histories and independent two-query challenges.
SIZES = {'smoke': (2048, 256), 'pilot': (4096, 512), 'full': (16384, 4096)}
METHODS = ('base', 'read', 'wrong', 'suffix', 'keep', 'recent', 'random')
CONTRASTS = (('read','base'), ('read','wrong'), ('read','suffix'),
             ('keep','recent'), ('keep','random'), ('keep','read'), ('keep','base'))
MODEL077 = '43ab51f3763b3cf4ff35bae0bea6e712143667a016ba18a34585b8ae57f7ba5e'
VOTES077 = '3b67572dc79a0416bb29d4acf67289dc9b9a2b2f9d91b73fb0f27d481a091106'


def _history(raw):
    """Every row ends immediately before the target in this file. Most recent byte first."""
    w = np.lib.stride_tricks.sliding_window_view(np.frombuffer(raw, np.uint8), WINDOW+1)
    return w[:, -2::-1], w[:, -1]


def _repeat(raw):
    """Training label only. Will this three-byte string recur in this file within 256?"""
    v = np.frombuffer(raw, np.uint8)
    key = (v[254:-2].astype(np.int64)*256 + v[255:-1])*256 + v[256:]
    pos = np.argsort(key, kind='stable')
    a, b = pos[:-1], pos[1:]
    y = np.zeros(len(pos), np.uint8)
    y[a] = (key[a] == key[b]) & (b-a <= WINDOW)
    return y


def _patterns(x):
    """Bit j compares the two histories j+1 places before a candidate and the query."""
    rows = np.zeros(x.shape, dtype=np.uint16)
    for d in range(1, DEPTH+1):
        rows[:, :-d] |= (x[:, d:] == x[:, d-1:d]).astype(np.uint16) << (d-1)
    return rows


def _expand(bits):
    return ((bits.reshape(-1, 1) >> np.arange(DEPTH, dtype=np.uint16)) & 1).astype(np.uint8)


def _fit(stage, seed, ex):
    manifest, extra, plan = corpus._plan(stage)
    def read(i, paths):
        if i and extra:
            return corpus._extra(extra, paths)
        return text._read(manifest, paths)
    chunks = [read(i, paths) for i, (paths, _) in enumerate(plan)]
    docs = [d for part in chunks for d in part.values()]
    history = [_history(d) for d in docs]
    x = np.concatenate([q[:, :6] for q, _ in history])
    y = np.concatenate([t for _, t in history])
    # No test documents are opened before all three fits and both lookups are frozen.
    model = corpus._sparse(ex, 'base', x, y)
    tags = np.concatenate([_repeat(d) for d in docs])
    lex = ex.fit('writer', np.column_stack([x[:, 0], y]), tags, [(1,), (0, 1)], 256)
    keys = np.arange(65536)
    pairs = np.column_stack([keys//256, keys%256]).astype(np.uint8)
    writer = lex.scores(pairs)[:, 1].copy()
    ids = np.random.default_rng([seed, 79001]).choice(len(x), SIZES[stage][0], replace=False)
    sample = np.empty((len(ids), WINDOW), np.uint8)
    start = 0
    for h, _ in history:
        hit = (ids >= start) & (ids < start+len(h))
        sample[hit] = h[ids[hit]-start]
        start += len(h)
    _check(start == len(y) and np.array_equal(sample[:, :6], x[ids]), 'reference rows')
    # The only supervision is whether this byte predicts the next byte on a training row.
    copy = (sample == y[ids, None]).astype(np.uint8).ravel()
    fit = ex.fit('reader', _expand(_patterns(sample)), copy, [tuple(range(DEPTH))], 2)
    reader = fit.scores(_expand(np.arange(1<<DEPTH)))[:, 1].copy()
    for lut in (reader, writer):
        lut.setflags(write=False)
    test = [read(i, paths) for i, (_, paths) in enumerate(plan)]
    digests = [sha256(d).digest() for d in docs+[d for part in test for d in part.values()]]
    _check(len(set(digests)) == len(digests), 'duplicate document')
    return model, reader, writer, test, len(y)


def _routes(x, reader, writer, random_indices):
    """Select addresses without target access. Equal scores prefer the most recent byte."""
    pattern = _patterns(x)
    strength = reader[pattern]
    best = strength.argmax(1)
    # A fixed raw window supplies candidate histories. This tests which addresses
    # to allow, not whether the raw backing window can be discarded.
    keys = x.astype(np.int64)
    keys[:, :-1] += 256*keys[:, 1:]
    priority = writer[keys]
    priority[:, -1] = -1  # No in-window predecessor at the oldest byte.
    top = np.argsort(-priority, axis=1, kind='stable')[:, :KEEP]
    eligible = np.zeros(x.shape, bool)
    np.put_along_axis(eligible, top, True, axis=1)
    prefix = np.zeros(1 << DEPTH, np.uint8)
    for j in range(DEPTH):
        mask = (1 << (j+1))-1
        prefix[(np.arange(1<<DEPTH) & mask) == mask] += 1
    indices = dict(read=best, wrong=(best+KEEP)%WINDOW, suffix=prefix[pattern].argmax(1),
                   keep=np.where(eligible, strength, -1).argmax(1),
                   recent=strength[:, :KEEP].argmax(1),
                   random=random_indices[strength[:, random_indices].argmax(1)])
    row = np.arange(len(x))
    out = {}
    for name, pick in indices.items():
        # Remove the width multiplier. A fixed threshold suppresses weak matches.
        # Wrong and suffix use precisely the full reader's bonus, changing only the byte.
        weight_index = best if name in ('wrong','suffix') else pick
        rate = np.minimum(strength[row, weight_index] >> 10, 65536)
        weight = np.maximum(0, rate-16384)*4//3
        out[name] = x[row, pick], weight, pick
    return out


def _forecast(scores, routes):
    """Integer predictions and sufficient data for scoring, before seeing any target."""
    row = np.arange(len(scores))
    winner = scores.argmax(1)
    totals = scores.sum(1)
    out = {}
    for name in METHODS:
        if name == 'base':
            value, bonus = winner, np.zeros(len(row), np.int64)
        else:
            value, weight, _ = routes[name]
            bonus = totals*weight//65536
        new = scores[row, value]+bonus
        old = scores[row, winner]
        take = (new > old) | ((new == old) & (value < winner))
        pred = np.where(take, value, winner).astype(np.uint8)
        out[name] = pred, value, bonus, totals+bonus
    return out


def _measure(model, reader, writer, test, random_indices):
    docs = {k: [] for k in METHODS}
    steps = []
    digest = {k: sha256() for k in METHODS}
    far = {k: 0 for k in METHODS[1:]}
    routing_ns = 0
    for source in test:
        for raw in source.values():
            h, truth = _history(raw)
            totals = {k: [0,0.,0] for k in METHODS}
            for j in range(0,len(h),4096):
                q = h[j:j+4096]
                scores = model.scores(np.ascontiguousarray(q[:, :6]))
                start = perf_counter_ns()
                routes = _routes(q, reader, writer, random_indices)
                answers = _forecast(scores, routes)
                routing_ns += perf_counter_ns()-start
                y = truth[j:j+4096]
                base_true = scores[np.arange(len(y)), y]
                for k,(pred,value,bonus,mass) in answers.items():
                    true_score = base_true+bonus*(value==y)
                    digest[k].update(pred.tobytes())
                    totals[k][0] += int((pred==y).sum())
                    totals[k][1] += float(np.log2(mass/true_score).sum())
                    totals[k][2] += int((bonus>0).sum())
                    if k != 'base':
                        far[k] += int(((routes[k][2]>=KEEP) & (bonus>0)).sum())
            steps.append(len(h))
            for k, (hits,loss,boosted) in totals.items():
                docs[k].append(dict(correct=hits, bits=loss/len(h), boosted=boosted))
    methods = {}
    for k in METHODS:
        methods[k] = dict(documents=docs[k], prediction_sha256=digest[k].hexdigest(),
                          accuracy=sum(d['correct'] for d in docs[k])/sum(steps),
                          bits_per_byte=float(np.average([d['bits'] for d in docs[k]],weights=steps)),
                          far_boosted=far.get(k,0))
    return methods, steps, routing_ns


def _challenge(seed, n):
    """Two queries about the same history. Both end in the same six bytes."""
    rng = np.random.default_rng([seed, 79002])
    record = rng.integers(97,123,(n,WINDOW),dtype=np.uint8)
    tags = rng.integers(65,91,(n,2,6),dtype=np.uint8)
    tags[:,1,-1] = 65+(tags[:,0,-1]-65 + rng.integers(1,26,n))%26
    suffix = np.frombuffer(b' code:',np.uint8)
    keys = np.concatenate((tags,np.broadcast_to(suffix,(n,2,6))),axis=2)
    first = rng.integers(10,size=n)
    values = (48+np.stack([first,(first+rng.integers(1,10,n))%10],axis=1)).astype(np.uint8)
    lags = np.stack([rng.integers(129,245,n),rng.integers(16,97,n)],axis=1)
    for b in range(2):
        pos = WINDOW-lags[:,b]
        record[np.arange(n)[:,None],pos[:,None]+np.arange(-DEPTH,0)] = keys[:,b]
        record[np.arange(n),pos] = values[:,b]
    both = np.repeat(record,2,axis=0)
    both[:,-DEPTH:] = keys.reshape(-1,DEPTH)
    return both[:,::-1], values, lags


def _probe(seed, n, reader, writer, random_indices):
    histories, answers, lags = _challenge(seed, n)
    routes = _routes(histories, reader, writer, random_indices)
    data = {}
    for k,(value,_,index) in routes.items():
        good = value.reshape(n,2)==answers
        _check(np.array_equal(good, index.reshape(n,2)+1==lags), 'probe value addresses')
        mask = np.packbits(good.ravel(), bitorder='little')
        data[k] = dict(far=int(good[:,0].sum()), near=int(good[:,1].sum()),
                       both=int(good.all(1).sum()), bits=b64encode(mask).decode('ascii'))
    return data


def _pair(d):
    return dict(n=len(d), gain=float(d.mean()), se=float(d.std(ddof=1)/np.sqrt(len(d))),
                better=int((d>0).sum()), worse=int((d<0).sum()))


def run(stage,seed,ex):
    model, reader, writer, test, train = _fit(stage,seed,ex)
    random_indices = np.sort(np.random.default_rng([seed,79003]).choice(WINDOW,KEEP,replace=False))
    methods, sizes, ns = _measure(model, reader, writer, test, random_indices)
    n = SIZES[stage][1]
    probe = _probe(seed, n, reader, writer, random_indices)
    if stage=='full':
        _check(ex.records['base']['model']['sha256']==MODEL077 and
               ex.records['base']['votes_sha256']==VOTES077, '077 reproduction')
    def loss(k):
        return np.array([row['bits'] for row in methods[k]['documents']])
    pairs = {a+'-'+b: _pair(loss(b)-loss(a)) for a,b in CONTRASTS}
    def gain(key):
        d = pairs[key]
        return d['gain'] > 2*d['se']
    decision = None
    if stage=='full':
        recall = probe['read']['both'] >= .8*n and probe['recent']['both']==0
        language = gain('read-base') and gain('read-wrong')
        retention = gain('keep-recent') and gain('keep-random')
        decision = dict(recall=recall, language=language, retention=retention,
                        passed=recall and language and retention)
    return dict(train=train, test=sum(sizes), methods=methods, pairs=pairs, probe=probe,
                probe_pairs=n, doc_sizes=sizes, files=[list(docs) for docs in test],
                route_ns=ns, decision=decision)


def verify(stage,seed,result,models,selection):
    r = result
    sample, n = SIZES[stage]
    sizes = r['doc_sizes']
    plan = corpus._plan(stage)[2]
    _check(not selection and r['files']==[test for _,test in plan] and
           len(sizes)==sum(len(p[1]) for p in plan) and min(sizes)>0 and
           sum(sizes)==r['test'] and r['probe_pairs']==n and r['route_ns']>0, 'split')
    _check(models.keys()=={'base','reader','writer'}, 'models')
    for k,(train,rows,c) in dict(base=(r['train'],r['test'],256),
                                 reader=(sample*WINDOW,1<<DEPTH,2),
                                 writer=(r['train'],65536,2)).items():
        m = models[k]
        _check((m['train'],m['score_rows'],m['vote_entries'])==(train,rows,rows*c)
               and m['model']['classes']==c, 'vote counts')
    if stage=='full':
        _check(r['train']==3567005 and r['test']==163853 and
               models['base']['model']['sha256']==MODEL077 and
               models['base']['votes_sha256']==VOTES077, '077 baseline')
        original = r['methods']['base']
        _check(sum(d['correct'] for d in original['documents'])==104078, '077 correct')
        _close(original['bits_per_byte'], 1.8497105503318705)
    _check(r['probe'].keys()==set(METHODS[1:]) and r['methods'].keys()==set(METHODS),'methods')
    for k,row in r['probe'].items():
        good = np.unpackbits(np.frombuffer(b64decode(row['bits'],validate=True),np.uint8),
                             bitorder='little').reshape(n,2).astype(bool)
        _check([row['far'],row['near'],row['both']]==[int(good[:,0].sum()),
               int(good[:,1].sum()),int(good.all(1).sum())], 'probe counts')
    _check(r['probe']['recent']['far']==0, 'short memory')
    for k, method in r['methods'].items():
        docs = method['documents']
        _check(len(docs)==len(sizes) and all(0<=d['correct']<=m and 0<=d['boosted']<=m
               and 0<=d['bits']<64 for d,m in zip(docs,sizes)) and
               0<=method['far_boosted']<=sum(d['boosted'] for d in docs),'document values')
        _close(method['accuracy'],sum(d['correct'] for d in docs)/r['test'])
        _close(method['bits_per_byte'],sum(d['bits']*m for d,m in zip(docs,sizes))/r['test'])
    _check(r['pairs'].keys()=={a+'-'+b for a,b in CONTRASTS}, 'controls')
    wins = {}
    for a,b in CONTRASTS:
        lhs,rhs = [r['methods'][k]['documents'] for k in (a,b)]
        d = np.array([y['bits']-x['bits'] for x,y in zip(lhs,rhs,strict=True)])
        wins[a+'-'+b] = _pair_check(r['pairs'][a+'-'+b],d)
    passed = (r['probe']['read']['both']>=.8*n, wins['read-base'] and wins['read-wrong'],
              wins['keep-recent'] and wins['keep-random'])
    gates = dict(zip(('recall','language','retention'),passed),passed=all(passed))
    _check(r['decision']==(gates if stage=='full' else None), 'decision')
