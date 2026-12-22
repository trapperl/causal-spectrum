"""Look for a common score by asking each capacity for its most valuable subset."""
from collections import Counter


def menus(options,parents):
    """Relax a pool to its cheapest eligible option per request."""
    owner = {x:i for i,row in enumerate(options) for x in row}
    available = set()
    for p in parents:
        costs = {}
        for x,w in p.weights.items():
            if x in owner:
                i = owner[x]
                costs[i] = min(w,costs.get(i,w))
        available.update(p.weights)
        yield p.space,sorted(costs.items())
    if not available.issuperset(owner):
        raise ValueError('uncovered option')


def best(menu,scores):
    """Minimum cost per score. Costs can be large binary integers."""
    space,items = menu
    states = {0:(0,0)}
    for i,c in items:
        w = scores[i]
        if not w:
            continue
        for s,(v,mask) in list(states.items()):
            if v+c<=space and (s+w not in states or v+c<states[s+w][0]):
                states[s+w] = v+c,mask|(1<<i)
    s = max(states)
    return s,states[s][1]


def discover(options,parents,steps):
    pools = list(menus(options,parents))
    scores = [0]*len(options)
    for _ in range(steps):
        answers = [best(pool,scores) for pool in pools]
        if sum(scores)>sum(val for val,_ in answers):
            return scores
        hits = Counter()
        for _,mask in answers:
            while mask:
                bit = mask&-mask
                hits[bit.bit_length()-1] += 1
                mask ^= bit
        update = [max(0,s+1-hits[i]) for i,s in enumerate(scores)]
        if update==scores:
            break
        scores = update


def verify(options,parents,scores):
    """Recompute all maxima. Neither the learned weights nor witnesses are trusted."""
    if len(options)!=len(scores) or any(type(s)!=int or s<0 for s in scores):
        raise ValueError('invalid scores')
    upper = sum(best(pool,scores)[0] for pool in menus(options,parents))
    if upper>=sum(scores):
        raise ValueError('no strict gap')
