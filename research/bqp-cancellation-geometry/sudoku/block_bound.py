"""Group vertices by walk counts. Prove scarcity between groups by integer algebra.

This special case expects thirteen groups of equal size. No group labels or
ordering are supplied. All thresholds are verified on the original graph.
"""
from itertools import combinations
from . import reuse


def positive(a):
    """Fraction-free symmetric elimination, positive leading minors required."""
    old = 1
    for i in range(len(a)):
        p = a[i][i]
        if p<=0:
            return False
        for j in range(i+1,len(a)):
            for k in range(j,len(a)):
                a[j][k] = (p*a[j][k]-a[i][j]*a[i][k])//old
        old = p
    return True


def sparse_pair(adj,left,right,L):
    """No two anticomplete subsets can both have more than L vertices."""
    r = len(left)
    a = [[int(y in adj[x]) for y in right] for x in left]
    edges = sum(map(sum,a))
    if not edges:
        return False
    # B = r^2 A - e J. Prove ||B||_2 < (L+1)e by a Gram matrix check.
    t = (L+1)*edges
    b = [[r*r*x-edges for x in row] for row in a]
    gram = [[t*t*(i==j)-sum(x*y for x,y in zip(u,v))
             for j,v in enumerate(b)] for i,u in enumerate(b)]
    return positive(gram)


def classify(rows):
    """Choose a center by its median radius for a group, then take r closest."""
    n = len(rows)
    r = n//13
    dist = [[0]*n for _ in range(n)]
    for i,j in combinations(range(n),2):
        d = sum((x-y)**2 for x,y in zip(rows[i],rows[j]))
        dist[i][j] = dist[j][i] = d
    left = set(range(n))
    groups = []
    while left:
        def key(i):
            return sorted(dist[i][j] for j in left)[(r-1)//2],i
        v = min(left,key=key)
        near = sorted(left,key=lambda j:(dist[v][j],j))[:r]
        groups.append(near)
        left.difference_update(near)
    return groups


def check(model,proof):
    if not proof or not model.weight or any(w!=1 for w in model.weight):
        return False
    n = len(model.weight)
    r = n//13
    L,groups = proof
    if type(L) is not int or not 0<=L<r or 4*r+9*L>=model.target:
        return False
    if (len(groups)!=13 or any(len(g)!=r for g in groups)
            or any(type(i) is not int for g in groups for i in g)
            or sorted(i for g in groups for i in g)!=list(range(n))):
        return False
    h = reuse.pattern()
    return all(sparse_pair(model.adj,groups[i],groups[j],L)
               for i,neigh in enumerate(h.adj) for j in neigh if i<j)


def discover(model,max_power=None):
    n = len(model.weight)
    if not n or n%13 or any(w!=1 for w in model.weight):
        return None
    r = n//13
    L = min(r-1,(model.target-1-4*r)//9)
    if L<0:
        return None
    rows = [[int(i==j) for i in range(n)] for j in range(n)]
    seen = set()
    for power in range(1,1+(n.bit_length() if max_power is None else max_power)):
        rows = [[sum(col) for col in zip(*(rows[j] for j in row))] if row else [0]*n
                for row in model.adj]
        groups = classify(rows)
        key = tuple(sorted(tuple(sorted(g)) for g in groups))
        if key in seen:
            continue
        seen.add(key)
        adj = [set() for _ in groups]
        for i,j in combinations(range(13),2):
            if sparse_pair(model.adj,groups[i],groups[j],L):
                adj[i].add(j)
                adj[j].add(i)
        if min(map(len,adj))<4:
            continue
        h = reuse.pattern()
        def order(f):
            i = len(f)
            if i==13:
                return f
            allowed = set(range(13)).difference(f)
            for j in h.adj[i]:
                if j<i:
                    allowed.intersection_update(adj[f[j]])
            for v in sorted(allowed):
                result = order(f+[v])
                if result:
                    return result
        f = order([])
        if f:
            cert = [L,[groups[i] for i in f]]
            if check(model,cert):
                return power,cert
    return None
