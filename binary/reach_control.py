"""100. Can a short uninterrupted stream teach a model to forecast and plan?"""
from base64 import b64decode,b64encode

import numpy as np

import extend_inputs as world
import next_hidden
import reach_branch as branch
import shared_run


DEPTH, HOLD, STEPS, GOALS = 6, 2, 128, 8
PLANS = 2**DEPTH
METHODS = ('two','four','eight')
CONTROLS = ('random','greedy','inverted','constant')


def _check(ok):
    if not ok:
        raise ValueError('Invalid control evidence')


def _plans():
    # Lexicographic order. Each decision holds its command for two steps.
    bits = (np.arange(PLANS)[:,None]>>np.arange(DEPTH-1,-1,-1))&1
    return np.repeat(bits,HOLD,axis=1).astype('u1')


def _rewards(frame,goals):
    # Count grains inside 8 x 8 tiles. Goals are sampled before any predictions.
    return ((frame==1).reshape(len(frame),8,8,8,8).sum((2,4))
            .reshape(len(frame),64)[:,goals].astype('u1'))


def _tree(initial,goals,step):
    # Share common prefixes, expanding every child in the same order as _plans.
    state = initial
    greedy = np.zeros(GOALS,dtype=int)
    for depth in range(DEPTH):
        state = np.repeat(state,2,axis=0)
        cmd = np.arange(len(state),dtype='u1')%2
        for _ in range(HOLD):
            state = step(state,cmd)
        scores = _rewards(state,goals)
        left = 2*greedy
        col = np.arange(GOALS)
        greedy = left+(scores[left+1,col]>scores[left,col])
    scores.setflags(write=False)
    return state,scores,greedy


def _observe(seed,stride):
    state = world._scenes(seed,100001,1)
    bits = np.random.default_rng([seed,100002]).integers(2,size=4,dtype='u1')
    commands = np.column_stack([bits,1-bits]).ravel()
    xs,ys = [],[]
    for c in commands:
        xs.append(world._window(state,c.reshape(1)))
        state = world._reference(state,c.reshape(1),stride)
        ys.append(state.ravel())
    return np.vstack(xs),np.concatenate(ys)


def _fit(x,y,seed):
    # No law, observation after the cutoff, or target-board data reach the learner.
    return {k:branch.learn(x[:m*4096],y[:m*4096],seed)
            for k,m in zip(METHODS,(2,4,8),strict=True)}


def _lock(rules,initial,goals,commands):
    test = np.repeat(initial,2,axis=0)
    paths = {k:branch.forecast(rule,test,commands,branch.step) for k,rule in rules.items()}
    endpoint,scores,greedy = _tree(initial,goals,lambda f,c:branch.step(rules['eight'],f,c))
    # Complementing every command permutes the menu and reverses its order.
    choices = dict(eight=scores.argmax(0),greedy=greedy,inverted=scores[::-1].argmax(0))
    for a in (endpoint,*choices.values()):
        a.setflags(write=False)
    return paths,endpoint,scores,choices


def _pack(v):
    return b64encode(v.astype('u1').tobytes()).decode('ascii')


def _case(seed,i):
    s = seed+i
    stride = branch.stride_for(s)
    x,y = _observe(s,stride)
    rules = _fit(x,y,s)
    initial = world._scenes(s,100003,1)
    rng = np.random.default_rng([s,100004])
    goals = rng.choice(64,GOALS,replace=False)
    bits = rng.integers(2,size=STEPS,dtype='u1')
    cmds = np.column_stack([bits,1-bits])
    paths,end,scores,choices = _lock(rules,initial,goals,cmds)
    # Truth starts only after forecasts and all decisions are fixed.
    truth = branch.forecast(stride,np.repeat(initial,2,axis=0),cmds,
                            lambda v,f,c:world._reference(f,c,v))
    # Score the whole menu independently, without the predictor's shared tree.
    final = np.repeat(initial,PLANS,axis=0)
    for cmd in _plans().T:
        final = world._reference(final,cmd,stride)
    actual = _rewards(final,goals)
    active = truth[-1]!=truth[-2]
    records = {}
    for k,path in paths.items():
        right = active & (path[-2]==truth[-2]) & (path[-1]==truth[-1])
        union = active | (path[-2]!=path[-1])
        root,nodes = rules[k]
        records[k] = dict(path_errors=(path!=truth).sum((0,2,3)).tolist(),
                          final_errors=int((path[-1]!=truth[-1]).sum()),hit=int(right.sum()),
                          union=int(union.sum()),root=root,nodes=nodes.tolist(),
                          path_sha256=world._hash(path))
    return dict(stride=list(stride),goals=goals.tolist(),active=int(active.sum()),paths=records,
                predicted=_pack(scores),actual=_pack(actual),
                choices={k:a.tolist() for k,a in choices.items()},
                exact_endpoints=int((final==end).all((1,2)).sum()),
                input_sha256=world._hash(x,y,initial,cmds),end_sha256=world._hash(end),
                truth_sha256=world._hash(truth,final))


def _scores(w):
    a,b = [np.frombuffer(b64decode(w[k],validate=True),'u1').reshape(PLANS,GOALS)
           for k in ('actual','predicted')]
    c = w['choices']
    _check(c['eight']==b.argmax(0).tolist() and c['inverted']==b[::-1].argmax(0).tolist()
           and set(c)=={'eight','greedy','inverted'} and a.max()<=64 and b.max()<=64
           and all(len(p)==GOALS and min(p)>=0 and max(p)<PLANS for p in c.values()))
    result = {k:a[p,np.arange(GOALS)] for k,p in c.items()}
    result.update(random=a.mean(0),constant=a[[0,-1]].max(0),best=a.max(0),worst=a.min(0))
    return result


def _stats(worlds):
    n = len(worlds)
    rates,curve = {},{}
    for k in METHODS:
        d = [w['paths'][k] for w in worlds]
        for w,r in zip(worlds,d,strict=True):
            _check(0<=r['hit']<=w['active']<=r['union']<=8192 and r['union']>0
                   and len(r['path_errors'])==2 and min(r['path_errors'])>=0
                   and max(r['path_errors'])<=4096*STEPS and 0<=r['final_errors']<=8192)
        rates[k] = (np.array([r['path_errors'] for r in d])==0).mean(1)
        curve[k] = dict(exact_paths=int(rates[k].sum()*2),
                        terminal=float(np.mean([r['hit']/r['union'] for r in d])),
                        last_errors=sum(r['final_errors'] for r in d),
                        median_bytes=float(np.median([2+8*len(r['nodes']) for r in d])))
    gains = {k:next_hidden._paired(rates['eight']-rates[k]) for k in ('two','four')}
    values = [_scores(w) for w in worlds]
    scores = {k:np.array([v[k] for v in values],float) for k in values[0]}
    best = scores['best']
    informative = best>scores['worst']
    optimal = best==scores['eight']
    _check(informative.any())
    paired = {k:next_hidden._paired((scores['eight']-scores[k]).mean(1)) for k in CONTROLS}
    plan = dict(goals=n*GOALS,informative=int(informative.sum()),
                optimal=int((optimal & informative).sum()),
                optimal_any={k:int(((scores[k]==best)&informative).sum())
                             for k in ('eight','greedy','inverted','constant')},
                regret=float((best-scores['eight']).mean()),
                means={k:float(v.mean()) for k,v in scores.items()},paired=paired,
                exact_boards=sum(w['exact_endpoints'] for w in worlds),boards=n*PLANS)
    activity = float(np.mean([w['active'] for w in worlds])/8192)
    decision = dict(exposure=activity>=.05 and plan['informative']>=.90*n*GOALS,
                    trajectory=curve['eight']['exact_paths']>=.80*2*n and
                               curve['eight']['terminal']>=.98,
                    improvement=gains['two']['supported'],
                    planning=plan['optimal']>=.90*plan['informative'] and plan['regret']<=.25
                             and all(paired[k]['supported'] for k in CONTROLS))
    decision['passed'] = all(decision.values())
    return dict(curve=curve,paired_exact=gains,activity=activity,plans=plan,decision=decision)


def run(seed,pilot=False):
    worlds = [_case(seed,i) for i in range(4 if pilot else 24)]
    return dict(seed=seed,pilot=pilot,worlds=worlds,evidence_sha256=shared_run.digest(worlds),
                **_stats(worlds))


def verify(result):
    worlds = result['worlds']
    _check(len(worlds)==(4 if result['pilot'] else 24)
           and result['evidence_sha256']==shared_run.digest(worlds))
    for i,w in enumerate(worlds):
        s = result['seed']+i
        _check(w['stride']==list(branch.stride_for(s)) and 0<=w['exact_endpoints']<=PLANS
               and w['goals']==np.random.default_rng([s,100004]).choice(64,GOALS,replace=False).tolist())
    for k,v in _stats(worlds).items():
        _check(result[k]==v)
