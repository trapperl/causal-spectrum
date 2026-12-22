"""Discover exact reductions of three-way nonnegative integer tables.

Nodes are (axis, label). Each undirected edge specifies a two-way total.
An answer is a multiset of triangles using each edge its specified number of times.
"""
from collections import Counter,defaultdict,deque
from itertools import combinations
from math import gcd

from . import bands,orbit_coordinates,profile_solver


def edge(g,u,v,w):
    for x,y in ((u,v),(v,u)):
        row = g.setdefault(x,{})
        row[y] = row.get(y,0)+w
        if not row[y]:
            del row[y]
            if not row:
                del g[x]


def margins(table):
    g = {}
    for triple,n in table.items():
        for u,v in combinations(triple,2):
            edge(g,u,v,n)
    return g


def axes(g):
    return tuple(sorted(v for v in g if v[0]==a) for a in range(3))


def between(g,X,Y):
    return {(x,y):g[x][y] for x in X for y in Y if y in g[x]}


def bounded(cap,left,right):
    """Integral bipartite flow with shortest augmenting paths and sparse arcs."""
    total = sum(left.values())
    if total!=sum(right.values()):
        return None
    source,sink = object(),object()
    residual = defaultdict(dict)
    def arc(u,v,n):
        residual[u][v] = n
        residual[v][u] = 0
    for x,n in left.items():
        arc(source,x,n)
    for y,n in right.items():
        arc(y,sink,n)
    for (x,y),n in cap.items():
        arc(x,y,n)
    while total:
        queue = deque([source])
        prev = {source:None}
        while queue and sink not in prev:
            u = queue.popleft()
            for v,n in residual[u].items():
                if n and v not in prev:
                    prev[v] = u
                    queue.append(v)
        if sink not in prev:
            return None
        path = []
        v = sink
        while v!=source:
            path.append((prev[v],v))
            v = prev[v]
        amount = min(residual[u][v] for u,v in path)
        for u,v in path:
            residual[u][v] -= amount
            residual[v][u] += amount
        total -= amount
    return Counter({(x,y):residual[y][x] for x,y in cap if residual[y][x]})


def profile(g,x):
    row = g[x]
    scale = gcd(*row.values())
    return x[0],tuple(sorted((v,n//scale) for v,n in row.items()))


def merge(g,x,y):
    """Absorb y in x, saving exactly the margins needed for the inverse."""
    if profile(g,x)!=profile(g,y):
        raise ValueError('nonproportional demands')
    old = g.pop(y)
    for v,n in old.items():
        del g[v][y]
        edge(g,x,v,n)
    return x,y,old


def fold(g,reverse=False):
    steps = []
    while True:
        seen = {}
        for x in sorted(g,reverse=reverse):
            key = profile(g,x)
            if key in seen:
                steps.append(merge(g,seen[key],x))
                break
            seen[key] = x
        else:
            return steps


def split(table,steps):
    """Restore every collapsed coordinate in reverse order."""
    for x,y,old in reversed(steps):
        a,b = (i for i in range(3) if i!=x[0])
        cap = {(t[a],t[b]):n for t,n in table.items() if x in t and n}
        want = [{v:n for v,n in old.items() if v[0]==i} for i in (a,b)]
        part = bounded(cap,*want)
        if part is None:
            raise ArithmeticError('proportional split failed')
        for (u,v),n in part.items():
            table[tuple(sorted((x,u,v)))] -= n
            table[tuple(sorted((y,u,v)))] += n
    return +table


def thin(g):
    """On an axis of size one or two, a single capacitated matching suffices."""
    A,B,C = sorted(axes(g),key=len)
    if not A:
        return Counter()
    x = A[0]
    cap = between(g,B,C)
    sub = bounded(cap,{y:g[x].get(y,0) for y in B},{z:g[x].get(z,0) for z in C})
    if sub is None:
        return None
    table = Counter()
    for (y,z),n in cap.items():
        k = sub[y,z]
        if k:
            table[tuple(sorted((x,y,z)))] = k
        if k<n:
            table[tuple(sorted((A[1],y,z)))] = n-k
    return table


def same(rows):
    return all(row==rows[0] for row in rows[1:])


def plan(g,z):
    """Certify that every matching of z extends, before selecting a matching."""
    if any(n!=1 for n in g[z].values()):
        return
    X,Y = (row for i,row in enumerate(axes(g)) if i!=z[0])
    R,E = [x for x in X if z in g[x]],[x for x in X if z not in g[x]]
    C,F = [y for y in Y if z in g[y]],[y for y in Y if z not in g[y]]
    if not E or not F:
        return
    # Outside vertices must agree except possibly for one missing transversal.
    for core,outer,spare in ((R,E,F),(C,F,E)):
        if not same([{v:n for v,n in g[x].items() if v not in spare} for x in outer]):
            return
        load = Counter()
        for x in core:
            load.update({k:n for k,n in g[x].items() if k[0]==z[0] and k!=z})
        if any(n>len(spare)*g[spare[0]].get(k,0) for k,n in load.items()):
            return
    cover = {}
    maximum = max(g[x].get(y,0) for x in E for y in F)
    for x in E:
        for y in F:
            if g[x].get(y,0)!=maximum:
                if x in cover or g[x].get(y,0)!=maximum-1:
                    return
                cover[x] = y
    if cover and (len(cover)!=len(E) or sorted(cover.values())!=F):
        return
    # Before filling any remaining core slot, each endpoint has spent
    # one unit on z and still has at least this slot to fill.
    cap = between(g,R,C)
    degree = Counter()
    for (x,y),n in cap.items():
        degree[x] += n
        degree[y] += n
    for x,y in cap:
        pool = sum(min(n,g[y].get(k,0)) for k,n in g[x].items()
                   if k[0]==z[0] and k!=z)
        if pool<=degree[x]+degree[y]-4:
            return
    return R,C,E,F,cover


def pivot_lift(original,z,plan_data,perm):
    R,C,E,F,cover = plan_data
    if sorted(perm)!=list(range(len(C))):
        raise ValueError('invalid matching')
    g = {x:row.copy() for x,row in original.items()}
    result = Counter()
    def put(x,y,k):
        t = tuple(sorted((x,y,k)))
        result[t] += 1
        for u,v in combinations(t,2):
            edge(g,u,v,-1)
    for x,j in zip(R,perm,strict=True):
        if C[j] not in g[x]:
            raise ValueError('unavailable edge')
        put(x,C[j],z)
    for x in R:
        for y in C:
            while y in g.get(x,{}):
                k = min(v for v in g[x] if v[0]==z[0] and v in g[y])
                put(x,y,k)
    # Fill a one-unit deficit with a temporary color. It can only occur
    # between spare vertices and can be moved back by renaming spare rows.
    if cover:
        for x,y in cover.items():
            for u,v in combinations((x,y,z),2):
                edge(g,u,v,1)
    steps = []
    for twins in (E,F):
        for x in twins[1:]:
            steps.append(merge(g,twins[0],x))
    e,f = E[0],F[0]
    small = Counter()
    for x,y in between(g,[x for x in R+[e] if x in g],C+[f]):
        if x==e and y==f:
            continue
        for k,n in g[y if x==e else x].items():
            if k[0]==z[0]:
                small[tuple(sorted((x,y,k)))] = n
    used = margins(small)
    for k,n in g[e].items():
        if k[0]==z[0]:
            remaining = n-used.get(e,{}).get(k,0)
            if remaining:
                small[tuple(sorted((e,f,k)))] = remaining
    if margins(small)!=g:
        raise ArithmeticError('residual totals disagree')
    restored = split(small,steps)
    if cover:
        inverse = {y:x for x,y in cover.items()}
        rename = {}
        for t in restored:
            if z in t:
                x,y = [v for v in t if v!=z]
                rename[x] = inverse[y]
        restored = Counter({tuple(sorted(rename.get(v,v) for v in t)):n
                            for t,n in restored.items() if z not in t})
    return result+restored


def required(g):
    """Across all axes, project to one vertex and find unavoidable triples.
    An integral flow using u units on an arc must use at least one there
    if the same projection with that arc deleted is impossible.
    """
    groups = axes(g)
    for z in sorted(g,key=lambda x:(len(g[x]),x)):
        X,Y = (vs for i,vs in enumerate(groups) if i!=z[0])
        left = {x:g[z][x] for x in X if x in g[z]}
        right = {y:g[z][y] for y in Y if y in g[z]}
        cap = between(g,left,right)
        flow = bounded(cap,left,right)
        if flow is None:
            return None
        fixed = Counter()
        for x,y in flow:
            n = cap.pop((x,y))
            if bounded(cap,left,right) is None:
                fixed[tuple(sorted((x,y,z)))] = 1
            cap[x,y] = n
        if fixed:
            return fixed
    return Counter()


def pivot(g):
    for z in sorted(g,key=lambda x:(len(g[x]),x)):
        data = plan(g,z)
        if not data:
            continue
        R,C,E,F,cover = data
        adj = [[j for j,y in enumerate(C) if y in g[x]] for x in R]
        info = dict(rule='pivot',pivot=z,size=len(R),edges=sum(map(len,adj)),
                    spares=(len(E),len(F)),repair=bool(cover))
        try:
            perm = bands.matching(adj)
        except ArithmeticError:
            return None,info
        return pivot_lift(g,z,data,perm),info


def discover(original,*,rotations=True,profiles=True):
    """Use only pair totals. Return sat with a lift, unsat, or unknown."""
    g = {x:row.copy() for x,row in original.items()}
    for x,row in g.items():
        if x[0] not in range(3) or not row or any(
                y[0]==x[0] or g[y].get(x)!=n or type(n)!=int or n<1 for y,n in row.items()):
            raise ValueError('invalid pair totals')
        a,b = (sum(n for y,n in row.items() if y[0]==i) for i in range(3) if i!=x[0])
        if a!=b:
            return 'unsat',None,dict(rule='imbalance')
    history = []
    while True:
        before = {x:row.copy() for x,row in g.items()}
        steps = fold(g)
        shape = tuple(map(len,axes(g)))
        if min(shape)<=2:
            table,info = thin(g),dict(rule='flow',shape=shape)
            break
        candidate = pivot(g)
        if candidate is None and steps:
            # A merge can hide a useful pivot. Try the earlier coordinates.
            candidate = pivot(before)
            if candidate is not None:
                steps = []
        if candidate is None and rotations:
            # Restrict to a verified family of joint orbits. Failure to find
            # a symmetric witness says nothing about the full problem.
            candidate = orbit_coordinates.discover(g)
            if candidate is None and steps:
                candidate = orbit_coordinates.discover(before)
                if candidate is not None:
                    steps = []
        if candidate is not None:
            table,info = candidate
            break
        forced = required(g)
        if forced is not None and not forced and profiles:
            candidate = profile_solver.discover(g)
            if candidate is None and steps:
                candidate = profile_solver.discover(before)
                if candidate is not None:
                    steps = []
            if candidate is not None:
                table,info = candidate
                break
        if not forced:
            info = dict(rule='local shortage' if forced is None else 'stalled',shape=shape)
            table = None
            break
        history.append((steps,forced))
        for t,n in forced.items():
            for u,v in combinations(t,2):
                edge(g,u,v,-n)
    info.update(folds=len(steps)+sum(len(s) for s,f in history),
                forced=sum(sum(f.values()) for s,f in history))
    if table is None:
        return ('unknown' if info['rule']=='stalled' else 'unsat'),None,info
    table = split(table,steps)
    for previous,fixed in reversed(history):
        table = split(table+fixed,previous)
    if margins(table)!=original or any(n<=0 for n in table.values()):
        raise ArithmeticError('invalid lifted table')
    return 'sat',table,info
