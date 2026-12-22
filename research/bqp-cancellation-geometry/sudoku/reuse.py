"""Map a verified independent-set bound into a larger conflict graph."""
from collections import Counter
from functools import lru_cache
from fractions import Fraction
from math import lcm

from . import overlap, weave


@lru_cache(maxsize=1)
def pattern():
    adj = [set() for _ in range(13)]
    for i,j in weave.circular(13,(1,5)):
        adj[i].add(j)
        adj[j].add(i)
    h = overlap.Model(5,(1,)*13,adj,())
    proof = overlap.conditioned(h,numeric=False)
    if not proof or not overlap.check(h,proof):
        raise ArithmeticError('missing local proof')
    return h


def images(h,model,budget):
    """One map per coefficient vector. Nonadjacent pattern vertices may coincide."""
    order = []
    while len(order)<len(h.adj):
        seen = set(order)
        def score(i):
            return len(seen & h.adj[i]),sum(len(seen & h.adj[j]) for j in h.adj[i])
        order.append(max((i for i in range(len(h.adj)) if i not in seen),key=score))
    prev = [sorted(order.index(j) for j in h.adj[i] if order.index(j)<a)
            for a,i in enumerate(order)]
    vals = []
    rows = {}
    def visit(i):
        nonlocal budget
        if i==len(order):
            key = tuple(sorted(vals))
            if key not in rows:
                rows[key] = [v for _,v in sorted(zip(order,vals))]
            return
        if not prev[i]:
            options = range(len(model.adj))
        else:
            options = model.adj[vals[prev[i][0]]]
            for j in prev[i][1:]:
                options = options & model.adj[vals[j]]
        for v in options:
            if budget is not None:
                if not budget:
                    return
                budget -= 1
            vals.append(v)
            visit(i+1)
            vals.pop()
    visit(0)
    return list(rows.values())


def check(model,cert):
    """Replay with one shared local proof. No discovery or floating point needed."""
    if not isinstance(cert,list) or len(cert)!=2:
        return False
    scale,terms = cert
    if type(scale) is not int or scale<=0 or not isinstance(terms,list):
        return False
    h = pattern()
    used = [0]*len(model.adj)
    total = 0
    for term in terms:
        if not isinstance(term,list) or len(term)!=2:
            return False
        a,f = term
        if type(a) is not int or a<=0 or not isinstance(f,list) or len(f)!=len(h.adj):
            return False
        if any(type(v) is not int or not 0<=v<len(used) for v in f):
            return False
        for i,neigh in enumerate(h.adj):
            if any(f[j] not in model.adj[f[i]] for j in neigh):
                return False
            used[f[i]] += a
        total += a*(h.target-1)
    return (total<scale*model.target and
            all(a>=scale*w for a,w in zip(used,model.weight)))


def discover(model,*,budget=2000000,numeric=False):
    """Capped prototype. Exact uniform pass, optional LP to reweight images."""
    h = pattern()
    if not model.weight or max(map(len,model.adj))<2:
        return None
    maps = images(h,model,budget)
    hits = Counter(v for f in maps for v in f)
    scale = min(hits[i]//w for i,w in enumerate(model.weight))
    if not scale and any(not hits[i] for i in range(len(model.weight))):
        return None
    cert = [scale,[[1,f] for f in maps]]
    if check(model,cert):
        return cert
    if not numeric:
        return None
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    cells = [(v,j) for j,f in enumerate(maps) for v in f]
    a = coo_matrix(([-1]*len(cells),tuple(zip(*cells))),shape=(len(hits),len(maps)))
    fit = linprog([h.target-1]*len(maps),A_ub=a.tocsr(),
                  b_ub=[-w for w in model.weight],method='highs')
    if fit.success:
        for denominator in (64,4096,1000000):
            q = [Fraction(float(x)).limit_denominator(denominator) for x in fit.x]
            scale = lcm(*(x.denominator for x in q))
            cert = [scale,[[int(scale*x),f] for x,f in zip(q,maps) if x>0]]
            if check(model,cert):
                return cert
    return None
