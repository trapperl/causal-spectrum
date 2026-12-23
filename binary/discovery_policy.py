"""Induce a binary finite-state correction from unexplained probe responses.

The learner sees old predictions and observations only. Three anonymous
actions are available. A state is a signature over selected future tests.
"""
from collections import Counter
from itertools import product

ACTIONS = (0,1,2)
MAX_STATES = 8
PREFIXES = tuple(w for length in range(6) for w in product(ACTIONS,repeat=length))
ZERO = {'next':[[0,0,0]],'out':[0]}


def output(machine,word):
    q = 0
    for a in word:
        q = machine['next'][q][a]
    return machine['out'][q]


def propose(residual):
    """Refine equal-context classes using a concrete prediction failure.

    Each counterexample supplies a continuation on which two merged histories
    disagree. Close the table under all actions again after every refinement.
    Keep intermediate proposals so validation can reject noise-driven splits.
    """
    suffixes = [()]
    representatives = [()]
    for _ in range(MAX_STATES):
        def signature(prefix):
            return tuple(residual(prefix+tail) for tail in suffixes)
        rows = {signature(w):i for i,w in enumerate(representatives)}
        edges = []
        for prefix in representatives:
            row = []
            for a in ACTIONS:
                extended = prefix+(a,)
                key = signature(extended)
                if key not in rows:
                    if len(rows)>=MAX_STATES:
                        return
                    rows[key] = len(rows)
                    representatives.append(extended)
                row.append(rows[key])
            edges.append(row)
        rule = dict(next=edges,out=[residual(w) for w in representatives])
        yield dict(rule=rule,access=list(representatives),tests=list(suffixes))
        mismatch = next((w for w in PREFIXES if residual(w)!=output(rule,w)),None)
        if mismatch is None:
            return
        # Compare the true continuation at each prefix with that at its
        # representative. Some transition must turn a match into a mismatch.
        state = 0
        for i,a in enumerate(mismatch):
            nxt = edges[state][a]
            tail = mismatch[i+1:]
            if residual(representatives[state]+(a,)+tail)!=residual(representatives[nxt]+tail):
                assert tail not in suffixes
                suffixes.append(tail)
                break
            state = nxt
        else:
            raise AssertionError('A mismatch must supply a separating suffix')


def learn(old,ask,validation):
    """Choose old, propose a new rule, or leave the anomaly unresolved.

    old(word) gives all three old binary predictions. ask(word) returns noisy
    repeated readings after reset. Validation contains different, longer probes.
    """
    samples = {}
    def observe(word):
        if word not in samples:
            if len(word)>12:
                raise ValueError('Query crosses the discovery boundary')
            reads = ask(word)
            if not reads or len(reads)%2==0 or not set(reads)<={0,1}:
                raise ValueError('Expected an odd number of binary readings')
            samples[word] = int(2*sum(reads)>len(reads))
        return samples[word]
    for w in PREFIXES:
        observe(w)
    counts = [sum(samples[w]!=old(w)[h] for w in PREFIXES) for h in range(3)]
    offered = [dict(rule=ZERO,base=h,access=[()],tests=[()]) for h in range(3)]
    # Use a shared log to compare different explanations. The simulator
    # provides no residual labels or training targets for the internal state.
    for h in range(3):
        for candidate in propose(lambda w:observe(w)^old(w)[h]):
            if candidate['rule']!=ZERO:
                offered.append(dict(candidate,base=h))
    hold = list(validation)
    if len(hold)!=96 or any(not 13<=len(w)<=16 or y not in (0,1) for w,y in hold):
        raise ValueError('Expected the 96 separate validation observations')
    def mistakes(candidate):
        return sum((old(w)[candidate['base']]^output(candidate['rule'],w))!=y
                   for w,y in hold)
    errors = [mistakes(c) for c in offered]
    # Two validation errors per additional predictive state and two for a
    # nonzero correction. An old rule pays nothing. Prefer old rules on ties.
    cost = [e+(2*len(c['rule']['next']) if i>=3 else 0)
            for i,(e,c) in enumerate(zip(errors,offered))]
    winner = min(range(len(cost)),key=lambda i:cost[i])
    chosen = offered[winner]
    status = 'open' if errors[winner]>8 else ('old' if winner<3 else 'new')
    # Unresolved proposals are retained for inspection only. Use the strongest
    # old validation prediction when an answer is forced.
    best = min(range(3),key=lambda i:(errors[i],counts[i],i))
    # Memory-free controls. One pools old response signatures, the other
    # predicts a correction using only the last two actions.
    votes = [Counter(),Counter()]
    for w in PREFIXES:
        votes[0][old(w)] += 2*samples[w]-1
        votes[1][w[-2:]] += 2*(samples[w]^old(w)[best])-1
    model = dict(chosen,status=status,best_old=best,queries=len(samples),
                 candidates=len(offered),fit_misses=counts,
                 old_misses=errors[:3],validation_misses=errors[winner])
    return model,votes


def forecasts(old,model,votes,word):
    responses = old(word)
    base = responses[model['best_old']]
    guessed = responses[model['base']] ^ output(model['rule'],word)
    chosen = base if model['status']=='open' else guessed
    simple = int(votes[0][responses]>0) if votes[0][responses] else base
    short = base ^ int(votes[1][word[-2:]]>0)
    return base,simple,short,chosen
