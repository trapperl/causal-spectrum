"""099. Conditional input discovery from two observations of a hidden motion law."""

import numpy as np

import extend_inputs as world
import lag_core
import lag_sand
import next_hidden
import shared_run


# Each node asks for one observed byte and reads one of three children.
# References 0, 1, 2 emit the corresponding byte. Others index earlier nodes.
DEPTH = 10
WIDTH = world.CMD+1
HORIZON = 32
METHODS = ("grouped","separate","prefix")


def learn(x,y,seed,group=True):
    """Branch-specific version of lag_core's integer conditional agreement score."""
    lag_core._rows(x,y)
    if x.shape[1]!=WIDTH or x.max()>2 or y.max()>2:
        raise ValueError('Expected three-symbol windows')
    order = np.random.default_rng([seed,9187]).permutation(WIDTH)
    nodes = []
    cache = {}

    def build(inputs,labels,cols,depth):
        counts = np.bincount(labels,minlength=3)
        majority = int(counts.argmax())
        if depth==DEPTH or counts[majority]==len(labels):
            return majority
        # lag_core._quality for every remaining column in one histogram.
        keys = (np.arange(len(cols))[:,None]*9 + inputs[:,cols].T*3 + labels)
        bins = np.bincount(keys.ravel(),minlength=9*len(cols)).reshape(-1,3,3)
        def quality(b):
            score = ((b*(b-1)).sum(2)*lag_core.SCALE//(b.sum(2)+1)).sum(1)
            # A constant question cannot make progress, even in a mixed leaf.
            score[(b.sum(2)>0).sum(1)<2] = -1
            return score
        scores = [quality(bins)]
        if group:
            # Let a question merge two symbols if this improves agreement.
            # Every possible singleton competes. No semantics are attached.
            totals = bins.sum(1)
            for j in range(3):
                scores.append(quality(np.stack([bins[:,j],totals-bins[:,j]],axis=1)))
        if np.max(scores)<0:
            return majority
        mode,idx = divmod(int(np.argmax(scores)),len(cols))
        col = int(cols[idx])
        children = []
        for value in (range(3) if not mode else (True,False)):
            take = (inputs[:,col]==value if not mode else
                    (inputs[:,col]==mode-1)==value)
            # A binary split can ask about the same input again at a lower level.
            remaining = cols[cols!=col] if not mode or value else cols
            children.append(build(inputs[take],labels[take],remaining,depth+1)
                            if take.any() else majority)
        if mode:
            children = [children[int(val!=mode-1)] for val in range(3)]
        if len(set(children))==1:
            return children[0]
        node = (col,*children)
        if node not in cache:
            cache[node] = 3+len(nodes)
            nodes.append(node)
        return cache[node]

    root = build(x,y,order,0)
    return root,np.asarray(nodes,dtype='<u2').reshape(-1,4)


def apply(rule,read):
    """Evaluate a compiled decision graph. The accessor supplies observed bytes."""
    root,nodes = rule
    out = [np.uint8(i) for i in range(3)]
    for address,a,b,c in nodes:
        data = read(int(address))
        out.append(np.where(data==0,out[a],np.where(data==1,out[b],out[c])))
    return out[root]


def _column(frame,cmd,address):
    if address==world.CMD:
        return cmd[:,None,None]
    y,x = divmod(address,world.WIDTH)
    return np.roll(frame,(world.RADIUS-y,world.RADIUS-x),axis=(1,2))


def step(rule,frame,cmd):
    data = {}
    def read(address):
        if address not in data:
            data[address] = _column(frame,cmd,address)
        return data[address]
    return np.broadcast_to(apply(rule,read),frame.shape)


def prefix(x,y,seed):
    ex = lag_core.Experiment('cpu')
    positions = ex.select(x,y,10,seed)
    fitted = ex.fit('prefix',x,y,lag_sand._groups(positions),3)
    # Evaluate the fitted voter for every key, with irrelevant columns zeroed.
    query = np.zeros((3**len(positions),WIDTH),'u1')
    key = np.arange(len(query))
    for j in reversed(positions):
        query[:,j] = key%3
        key //= 3
    table = fitted.predict(query)
    return tuple(map(int,positions)),table


def prefix_step(rule,frame,cmd):
    positions,table = rule
    key = np.zeros(frame.shape,'i4')
    for address in positions:
        key *= 3
        key += _column(frame,cmd,address)
    return table[key]


def stride_for(seed):
    # Nonzero canonical offsets. A sign is chosen later by the public command.
    choices = [(i,j) for i in range(4) for j in range(-3,4) if i or j>0]
    return choices[int(np.random.default_rng([seed,99001]).integers(len(choices)))]


def observations(start,commands,stride,paired):
    # In a stream the second command sees the outcome of the first.
    a,b = np.asarray(commands,dtype='u1').reshape(2,1)
    first = world._reference(start,a,stride)
    second = start if paired else first
    inputs = world._window(np.concatenate([start,second]),np.concatenate([a,b]))
    targets = np.concatenate([first,world._reference(second,b,stride)]).ravel()
    return inputs,targets


def forecast(rule,start,commands,predict):
    cur = start
    path = []
    for cmd in commands:
        cur = predict(rule,cur,cmd)
        path.append(cur)
    result = np.stack(path)
    result.setflags(write=False)
    return result


def _lock(x,y,seed,start,commands):
    paths,metadata = {},{}
    for k in METHODS:
        if k=='prefix':
            rule = prefix(x,y,seed)
            predict = prefix_step
            meta = dict(addresses=list(rule[0]),nbytes=2*len(rule[0])+rule[1].nbytes,
                        table_sha256=world._hash(rule[1]))
        else:
            rule = learn(x,y,seed,group=k=='grouped')
            predict = step
            root,nodes = rule
            meta = dict(addresses=np.unique(nodes[:,0]).tolist(),nbytes=2+nodes.nbytes,
                        root=root,nodes=nodes.tolist())
        p = forecast(rule,start,commands,predict)
        paths[k] = p
        metadata[k] = dict(**meta,path_sha256=world._hash(p))
    return paths,metadata


def _trial(seed,i):
    s = seed+i
    stride = stride_for(s)
    start = world._scenes(s,99002,1)
    rng = np.random.default_rng([s,99004])
    bit = int(rng.integers(2))
    data = [observations(start,[bit,1-bit],stride,paired) for paired in (True,False)]
    scene = world._scenes(s,99003,1)
    test = np.repeat(scene,2,axis=0)
    first = rng.integers(2,size=HORIZON,dtype='u1')
    commands = np.column_stack([first,1-first])
    cases = [_lock(x,y,s,test,commands) for x,y in data]
    # Neither calibration condition sees a test outcome until both have committed.
    truth = forecast(stride,test,commands,lambda v,x,c:world._reference(x,c,v))
    active = truth[-1]!=truth[-2]
    records = {}
    for scenario,(paths,metadata) in zip(('pair','stream'),cases,strict=True):
        for k,p in paths.items():
            hit = active & (p[-1]==truth[-1]) & (p[-2]==truth[-2])
            union = active | (p[-1]!=p[-2])
            err = (p!=truth).sum((0,2,3))
            metadata[k].update(hit=int(hit.sum()),union=int(union.sum()),
                               path_errors=err.tolist(),last_errors=int((p[-1]!=truth[-1]).sum()))
        records[scenario] = metadata
    return dict(stride=list(stride),first=bit,active=int(active.sum()),
                data_sha256=world._hash(*data[0],*data[1],scene,commands),
                truth_sha256=world._hash(truth),**records)


def _check(test):
    if not test:
        raise ValueError('Invalid branch evidence')


def _stats(worlds):
    n = len(worlds)
    scores = {}
    activity = float(np.mean([r['active'] for r in worlds])/(2*world.SIDE**2))
    for scenario in ('pair','stream'):
        exact,overlap = {},{}
        summary = {}
        for k in METHODS:
            entries = [w[scenario][k] for w in worlds]
            for w,e in zip(worlds,entries,strict=True):
                _check(0<=e['hit']<=w['active']<=e['union']<=2*world.SIDE**2 and e['union']>0
                       and len(e['path_errors'])==2 and min(e['path_errors'])>=0
                       and max(e['path_errors'])<=HORIZON*world.SIDE**2
                       and 0<=e['last_errors']<=min(sum(e['path_errors']),2*world.SIDE**2))
                if k=='prefix':
                    _check(e['nbytes']==59069 and len(set(e['addresses']))==10)
                else:
                    nodes = e['nodes']
                    _check(e['nbytes']==2+8*len(nodes) and 0<=e['root']<3+len(nodes)
                           and sorted({j[0] for j in nodes})==e['addresses'])
                    for j,(a,*refs) in enumerate(nodes):
                        _check(0<=a<WIDTH and len(refs)==3 and 0<=min(refs)<=max(refs)<j+3)
            overlap[k] = np.array([e['hit']/e['union'] for e in entries])
            exact[k] = (np.array([e['path_errors'] for e in entries])==0).mean(1)
            sizes = [e['nbytes'] for e in entries]
            summary[k] = dict(exact_paths=int(exact[k].sum()*2),
                              terminal=float(overlap[k].mean()),
                              total_errors=sum(sum(e['path_errors']) for e in entries),
                              last_errors=sum(e['last_errors'] for e in entries),
                              bytes_range=[min(sizes),max(sizes)],
                              bytes_median=float(np.median(sizes)),
                              only_causal=sum(set(e['addresses'])==set(world._oracle(w['stride']))
                                              for e,w in zip(entries,worlds,strict=True)))
        comparisons = {k:dict(exact=next_hidden._paired(exact['grouped']-exact[k]),
                              terminal=next_hidden._paired(overlap['grouped']-overlap[k]))
                       for k in METHODS[1:]}
        scores[scenario] = dict(methods=summary,paired=comparisons)
    checks = dict(activity=activity>=.05)
    for name,summary in scores.items():
        main = summary['methods']['grouped']
        checks[name] = (main['exact_paths']>=.80*2*n and main['terminal']>=.98 and
                        main['bytes_median']<=256 and all(
                            pair['exact']['supported'] for pair in summary['paired'].values()))
    checks['passed'] = all(checks.values())
    return dict(activity=activity,scores=scores,decision=checks)


def run(seed,pilot=False):
    worlds = [_trial(seed,i) for i in range(4 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,evidence_sha256=shared_run.digest(worlds),
                **_stats(worlds))


def verify(result):
    worlds = result['worlds']
    _check(len(worlds)==(4 if result['pilot'] else 24)
           and result['evidence_sha256']==shared_run.digest(worlds))
    for i,w in enumerate(worlds):
        _check(w['stride']==list(stride_for(result['seed']+i)) and w['first'] in (0,1))
    for k,v in _stats(worlds).items():
        _check(result[k]==v)
