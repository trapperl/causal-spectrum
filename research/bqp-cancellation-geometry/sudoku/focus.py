"""Discover a support for the square test, or assemble a transformation from blocks."""
from . import borrow,phases,tight


def blocks(graph):
    """Iterative low-link decomposition. Each bridge gets its own two-row block."""
    n = len(graph)
    order,low,parent = [-1]*n,[0]*n,[-1]*n
    count = 0
    edges = []
    for root in range(n):
        if order[root]>=0:
            continue
        stack = [(root,iter(sorted(graph[root])))]
        order[root] = low[root] = count
        count += 1
        while stack:
            i,it = stack[-1]
            j = next(it,None)
            if j is None:
                stack.pop()
                p = parent[i]
                if p>=0:
                    low[p] = min(low[p],low[i])
                    if low[i]>=order[p]:
                        part = set()
                        while True:
                            pair = edges.pop()
                            part.update(pair)
                            if pair==(p,i):
                                break
                        yield sorted(part)
                continue
            if order[j]<0:
                parent[j] = i
                edges.append((i,j))
                order[j] = low[j] = count
                count += 1
                stack.append((j,iter(sorted(graph[j]))))
            elif j!=parent[i] and order[j]<order[i]:
                edges.append((i,j))
                low[i] = min(low[i],order[j])


def induced(graph,part):
    ids = {i:j for j,i in enumerate(part)}
    return [{ids[j] for j in graph[i] if j in ids} for i in part]


def pieces(graph,part):
    left = set(part)
    while left:
        q = [left.pop()]
        for i in q:
            other = left&graph[i]
            q.extend(other)
            left -= other
        yield sorted(q)


def direction(graph):
    """Emphasize the least adjacency eigenvalue. Only integer operations."""
    n = len(graph)
    d = max(map(len,graph))
    v = [1]+[0]*(n-1)
    for _ in range(12*n.bit_length()):
        v = [d*v[i]-sum(v[j] for j in nb) for i,nb in enumerate(graph)]
    return v


def cut(v):
    """Find the largest multiplicative gap, excluding empty and singleton tails."""
    order = sorted(range(len(v)),key=lambda i:abs(v[i]))
    a,b,pos = 2,1,None
    for i in range(2,len(v)-1):
        x,y = abs(v[order[i]]),max(1,abs(v[order[i-1]]))
        if x*b>a*y:
            a,b,pos = x,y,i
    if pos is not None:
        yield order[:pos]
        yield order[pos:]


def obstructed(graph,k,v):
    """A nonpositive quadratic value prevents a full positive certificate."""
    n = len(graph)
    return (sum(map(len,graph))*sum(x*x for x in v)+
            n*(k-1)*sum(v[i]*sum(v[j] for j in nb) for i,nb in enumerate(graph)))<=0


def local(graph,k):
    """Return a proved subset, or a template for this entire block, or neither."""
    n = len(graph)
    if n==2:
        return None,[0,1]
    if k in (3,4):
        t = phases.template(graph,k,1)
        if t is not None:
            return None,t
    v = direction(graph)
    if not obstructed(graph,k,v):
        if phases.positive(graph,k):
            return list(range(n)),None
    for side in cut(v):
        for part in pieces(graph,side):
            if len(part)<=k:
                continue
            g = induced(graph,part)
            if not obstructed(g,k,direction(g)) and phases.positive(g,k):
                return part,None
    return None,phases.template(graph,k) if k in (3,4) else None


def glue(graph,k,plans):
    """Parent blocks precede children. Rename labels at the shared vertex."""
    result = [None]*len(graph)
    for part,t in reversed(plans):
        common = [(a,result[i]) for i,a in zip(part,t,strict=True) if result[i] is not None]
        if len(common)>1:
            raise ArithmeticError('invalid block order')
        rename = list(range(k))
        if common:
            x,y = common[0]
            rename[x],rename[y] = y,x
        for i,a in zip(part,t):
            result[i] = rename[a]
    phases.verify(graph,k,result)
    return result


def discover(rows,bad,*,budget=None):
    maps = []
    for ids,table,g,ports in phases.regions(rows,bad):
        k = len(table[0])
        if len(ids)<3:
            continue
        plans = []
        parts = list(blocks(g))
        for part in parts:
            h = induced(g,part)
            selected,t = local(h,k)
            if selected is not None:
                return {'subset':[ids[part[j]] for j in selected]}
            if t is not None:
                plans.append((part,t))
            elif budget or (budget is None and len(h)<=10):
                from .focus_weights import find
                hit = find(h,k,2500 if budget is None else budget)
                if hit is not None:
                    selected,weights = hit
                    return {'subset':[ids[part[j]] for j in selected],'weights':weights}
        if len(plans)==len(parts) and phases.edge(g,ports):
            maps.append((ids[0],glue(g,k,plans)))
        elif len(parts)>1:
            # Preserve the older whole-region test if a local search failed.
            if not obstructed(g,k,direction(g)) and phases.positive(g,k):
                return {'subset':ids}
            if k in (3,4) and phases.edge(g,ports):
                pattern = phases.template(g,k)
                if pattern is not None:
                    maps.append((ids[0],pattern))
    return {'maps':maps}


def check(rows,bad,proof):
    """Replay only the selected constraints. No reliance on how they were found."""
    part = proof['subset']
    if (len(part)<2 or any(type(i)!=int or not 0<=i<len(rows) for i in part)
            or len(set(part))!=len(part)):
        raise ValueError('invalid subset')
    reduced = tuple(rows[i] for i in part)
    k = len(reduced[0])
    g = borrow.adjacency(reduced,bad)
    # Every edge used in the matrix must be an aligned inequality.
    # In particular, a partial link between valid regions is insufficient.
    covered = {i for ids,_,_,ports in phases.regions(reduced,bad) if not ports for i in ids}
    if (k<3 or any(len(r)!=k for r in reduced)
            or any(nb and i not in covered for i,nb in enumerate(g))):
        raise ValueError('invalid local coordinates')
    if 'weights' in proof:
        from .focus_weights import verify
        ok = verify(g,k,proof['weights'])
    else:
        ok = phases.positive(g,k)
    if ok:
        return
    raise ValueError('invalid subset certificate')


def solve(rows,bad,*,reduce=True,parity=True,budget=None):
    proof = discover(rows,bad,budget=budget)
    if 'subset' in proof:
        return 'unsat',None,{'focus':proof}
    status,x = phases.finish(rows,bad,proof,checking=False,reduce=reduce,parity=parity)
    return status,x,{'phase':proof}


def replay(rows,bad,cert):
    if 'focus' in cert:
        check(rows,bad,cert['focus'])
        return 'unsat',None
    return phases.replay(rows,bad,cert)


def deductions(equations):
    first = tight.deductions(equations)
    return first if first[0] else borrow.signed(equations,engine=solve)


def construct(equations):
    return borrow.signed(equations,witness=True,engine=solve)
