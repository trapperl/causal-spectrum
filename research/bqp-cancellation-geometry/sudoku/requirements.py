"""Derive admissible operations by pulling conflicts back through a feature map."""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product

from . import focus, invent, operations


def relation(g,x,y):
    return 0 if x==y else 1 if y in g[x] else 2


def slot(r,a,b):
    return 4*r+2*a+b


def square(g):
    for x,nb in enumerate(g):
        for z in sorted(nb):
            if x<z:
                for y in range(len(g)):
                    yield (x,y),(z,y)
                    yield (y,x),(y,z)


def types(g,mask):
    bits = [mask>>x & 1 for x in range(len(g))]
    return {(x,y):slot(relation(g,x,y),a,b)
            for x,a in enumerate(bits) for y,b in enumerate(bits)}


def optimize(weights,clauses):
    """Drop at least one endpoint of each learned conflict, retaining maximum weight."""
    @lru_cache(None)
    def best(selected):
        for c in clauses:
            if c&selected==c:
                return max(best(selected ^ (1<<i)) for i in weights if c>>i & 1)
        return sum(w for i,w in weights.items() if selected>>i & 1),selected
    return best(sum(1<<i for i in weights))


def fit(g,mask,edges):
    cells = types(g,mask)
    weights = Counter(cells.values())
    clauses = {}
    while True:
        score,table = optimize(weights,clauses)
        failed = {}
        for u,v in edges:
            c = (1<<cells[u]) | (1<<cells[v])
            if c&table==c:
                failed.setdefault(c,(u,v))
        if not failed:
            return dict(score=score,table=table,mask=mask,trace=list(clauses.values()))
        # Prefer unary counterexamples. Each one rules out a whole class of cells.
        c = min(failed,key=lambda x:(x.bit_count(),x))
        clauses[c] = failed[c]


def synthesize(g,masks=None):
    """Default exhaustive bit search is intended for small factors only."""
    if masks is None:
        if len(g)>12:
            raise ValueError('supply marker proposals for larger factors')
        masks = range(1<<len(g))
    edges = list(square(g))
    return max((fit(g,m,edges) for m in masks),key=lambda r:r['score'])


def selection(g,table,mask):
    return {cell for cell,i in types(g,mask).items() if table>>i & 1}


@lru_cache(None)
def local(table,pattern):
    """Find all inputs on which the two table lookups do not collide."""
    arity = 1+max(k for _,i,j in pattern for k in (i,j))
    rows = list(product(range(2),repeat=arity))
    good = [row for row in rows if not all(
        table>>slot(r,row[i],row[j]) & 1 for r,i,j in pattern)]
    if len(good)==len(rows):
        return
    model = invent.learn((2,)*arity,good)
    if not model.exact or any(model.accepts(r)!=(r in good) for r in rows):
        raise ArithmeticError('inexact local precondition')
    return model


def requirements(g,table):
    """Compile a frozen table to equations on unknown bits and a quadratic score."""
    laws = {}
    for edge in square(g):
        names = sorted(set(edge[0]+edge[1]))
        pattern = tuple((relation(g,x,y),names.index(x),names.index(y)) for x,y in edge)
        model = local(table,pattern)
        if model:
            laws[tuple(names),model] = edge
    score = defaultdict(int)
    for x,y in product(range(len(g)),repeat=2):
        r = relation(g,x,y)
        a,b,c,d = [table>>slot(r,i,j)&1 for i,j in product(range(2),repeat=2)]
        score[()] += a
        score[x,] += c-a
        score[y,] += b-a
        score[tuple(sorted({x,y}))] += d-b-c+a
    return laws,{k:v for k,v in score.items() if v}


def evaluate(contract,mask):
    laws,score = contract
    if any(not model.accepts(tuple(mask>>i & 1 for i in indices))
           for indices,model in laws):
        return
    return sum(c for indices,c in score.items() if all(mask>>i & 1 for i in indices))


def replay(h,cert):
    base,coords = cert['base'],cert['coords']
    if (len(set(base))!=len(base) or any(type(x)!=int or not 0<=x<len(h) for x in base)
            or len(base)**2!=len(h) or any(len(row)!=2 for row in coords)):
        raise ValueError('invalid layer')
    g = focus.induced(h,base)
    t,m = cert['table'],cert['mask']
    if (type(t)!=int or not 0<=t<4096 or type(m)!=int or not 0<=m<1<<len(g)
            or not operations.valid_chart(h,g,coords)):
        raise ValueError('invalid table or coordinates')
    picked = selection(g,t,m)
    chosen = {i for i,row in enumerate(coords) if tuple(row) in picked}
    if len(chosen)!=cert['score'] or any(h[i]&chosen for i in chosen):
        raise ValueError('invalid selection')
    return chosen


def discover(h,parts):
    if not parts or len(h)>144 or len(parts[0])**2!=len(h):
        return
    data = operations.chart(h,parts)
    if data is None:
        return
    g,coords = data
    if len(g)**2!=len(h):
        return
    cert = synthesize(g)
    cert.update(base=list(next(p for p in parts if 0 in p)),coords=coords)
    return replay(h,cert),cert
