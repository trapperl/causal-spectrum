"""Discover joint rotations of three unit pair margins and lift orbit covers.

The inputs are anonymous labels (axis, name). The chart lists the labels
of each axis in cyclic order, optionally followed by a stationary label.
No failure here is an infeasibility certificate for the original table.
"""
from collections import Counter
from itertools import chain,combinations,product

from . import map_search,rotation
from .sudoku import forms,insert


def linked(g,axes):
    """Use the existing matching/complement transport to align three axes."""
    data = map_search.matching_links(g,dict(enumerate(axes)))
    if not data:
        return
    links,_ = data
    X = axes[0]
    if any(len(links[x])!=2 for x in g):
        return
    # A round trip either identifies corresponding labels or gives a
    # permutation from which a common cyclic order can sometimes be read.
    step = {x:links[links[links[x][1]][2]][0] for x in X}
    if any(x!=step[x] for x in X):
        order = [X[0]]
        while step[order[-1]] not in order:
            order.append(step[order[-1]])
        if len(order)!=len(X):
            return
        X = order
    return [X,[links[x][1] for x in X],[links[x][2] for x in X]]


def circle(g,X,Y):
    """Infer neighbors on an axis by maximum overlap on the opposite axis."""
    n = len(X)
    masks = [set(g[x]).intersection(Y) for x in X]
    pairs = {(i,j):len(masks[i]&masks[j]) for i,j in combinations(range(n),2)}
    best = max(pairs.values())
    adj = [set() for _ in X]
    for (i,j),score in pairs.items():
        if score==best:
            adj[i].add(j)
            adj[j].add(i)
    if any(len(row)!=2 for row in adj):
        return
    order = [0,min(adj[0])]
    while len(order)<n:
        nxt, = adj[order[-1]]-{order[-2]}
        if nxt==0:
            return
        order.append(nxt)
    if n%2:
        # Check the odd clock using the parity and period learner.
        record = rotation.discover(adj)
        if not record or 'coordinates' not in record:
            return
        shift, = rotation.translations(adj,record)
        order = [0]
        for _ in range(n-1):
            order.append(shift[order[-1]])
    return [X[i] for i in order]


def frames(g):
    """Generate proposals. Every actual edge must pass the translation check."""
    axes = [sorted(x for x in g if x[0]==i) for i in range(3)]
    n = len(axes[0])
    if n<3 or any(len(X)!=n for X in axes) or any(w!=1 for row in g.values() for w in row.values()):
        return
    # Validate regular degrees before invoking matching_links.
    if any(len({sum(y[0]==j for y in g[x]) for x in X})!=1
           for X in axes for j in range(3)):
        return
    chart = linked(g,axes)
    if chart:
        yield 'links',chart,n
        if n>=4:
            yield 'links',chart,n-1
        return
    options = []
    for i,X in enumerate(axes):
        choices = []
        for j,Y in enumerate(axes):
            if j==i:
                continue
            seq = circle(g,X,Y)
            if seq and seq not in choices:
                choices.append(seq)
        if not choices:
            return
        options.append(choices)
    for X,Y,Z in product(*options):
        for y,z in product((1,-1),repeat=2):
            yield 'overlap',[X,Y[::y],Z[::z]],n


def key(i,j,a,b,r):
    if a==r:
        return i,j,-1
    if b==r:
        return i,j,-2
    return i,j,(b-a)%r


def signature(t,r):
    return tuple(key(i,j,t[i],t[j],r) for i,j in combinations(range(3),2))


def quotient(g,chart,r):
    """A pair orbit has r edges. No fixed-fixed edge is admitted."""
    if type(r)!=int or r<3 or len(chart)!=3 or len({len(X) for X in chart})!=1:
        raise ValueError('invalid period or axes')
    index = {}
    for i,X in enumerate(chart):
        if len(X) not in (r,r+1):
            raise ValueError('invalid axis length')
        for a,x in enumerate(X):
            if x[0]!=i or x in index:
                raise ValueError('invalid coordinate')
            index[x] = a
    if set(index)!=set(g):
        raise ValueError('missing coordinate')
    counts = Counter()
    for x,nb in g.items():
        for y,w in nb.items():
            if w!=1 or g[y].get(x)!=1 or x[0]==y[0]:
                raise ValueError('expected unit margins')
            if x[0]<y[0]:
                a,b = index[x],index[y]
                if a==b==r:
                    return
                counts[key(x[0],y[0],a,b,r)] += 1
    if all(n==r for n in counts.values()):
        return set(counts)


def ordered(values,r):
    """Rank the support starting immediately after a largest circular gap."""
    s = sorted(values)
    if not s:
        return []
    j = max(range(len(s)),key=lambda i:(s[i]-s[i-1])%r)
    return s[j:]+s[:j]


def line(needs,r):
    """Synthesize an affine map on residues or on ranks within the support."""
    A,B,C = [ordered([k for i,j,k in needs if (i,j)==pair and k>=0],r)
             for pair in combinations(range(3),2)]
    spokes = {k for k in needs if k[2]<0}
    if len(A)!=len(B) or len(A)!=len(C) or len(spokes) not in (0,6):
        return
    # An unbroken cycle must preserve the sum of the two differences.
    if not spokes and (sum(B)-sum(A)-sum(C))%r:
        return
    for kind,m in (('residues',r),('ranks',len(A))):
        for a,b in product(range(m),repeat=2):
            pairs = [(d,(a*d+b)%r if kind=='residues' else B[(a*i+b)%m])
                     for i,d in enumerate(A)]
            for omit in (A if spokes else [None]):
                chosen = [(0,d,e) for d,e in pairs if d!=omit]
                used = {e for _,d,e in chosen}
                gaps = {(e-d)%r for _,d,e in chosen}
                if len(used)!=len(chosen) or len(gaps)!=len(chosen):
                    continue
                if not used.issubset(B) or not gaps.issubset(C):
                    continue
                if spokes:
                    u, = set(B)-used
                    v, = set(C)-gaps
                    chosen.extend(((0,omit,r),(0,r,u),(r,0,v)))
                return chosen,dict(method=kind,slope=a,offset=b,omitted=omit)


def parity(needs,r):
    """Exact on binary groups, or at logarithmic nullity after reduction mod two."""
    groups = {k:[] for k in sorted(needs)}
    triples = []
    # Translate the first moving coordinate to zero.
    normal = ((0,d,e) for d,e in product(range(r+1),repeat=2) if d!=r or e!=r)
    other = ((r,0,v) for v in range(r))
    for t in chain(normal,other):
        sig = signature(t,r)
        if all(k in needs for k in sig):
            triples.append(t)
            for k in sig:
                groups[k].append(len(triples))
    piv = {}
    for ids in groups.values():
        insert(piv,1+sum(1<<j for j in ids))
    if 0 in piv:
        return
    dimension = len(triples)-len(piv)
    binary = all(len(ids)<=2 for ids in groups.values())
    if not binary and dimension>len(groups).bit_length():
        return
    basis = forms(piv,len(triples))
    for i in range(1 if binary else 1<<dimension):
        mask = 2*i+1
        chosen = [t for t,v in zip(triples,basis[1:]) if (v&mask).bit_count()%2]
        # Every group has odd coverage. Equality of total incidences
        # forces each individual coverage to be exactly one.
        if 3*len(chosen)==len(groups):
            return chosen,dict(method='parity',dimension=dimension,binary=binary)


def replay(g,record):
    """Verify a partition of pair orbits and develop it in the original coordinates."""
    chart = [[tuple(x) for x in row] for row in record['axes']]
    r = record['period']
    needs = quotient(g,chart,r)
    if not needs:
        raise ValueError('unverified translation')
    table = Counter()
    for t in record['representatives']:
        if (len(t)!=3 or any(type(a)!=int or not 0<=a<len(X) for a,X in zip(t,chart))
                or t.count(r)>1):
            raise ValueError('invalid representative')
        for k in signature(t,r):
            if k not in needs:
                raise ValueError('forbidden or repeated pair orbit')
            needs.remove(k)
        for step in range(r):
            table[tuple(X[r if a==r else (a+step)%r] for a,X in zip(t,chart))] += 1
    if needs:
        raise ValueError('uncovered pair orbit')
    return table


def discover(g):
    """Find a constructive restriction. A failed symmetry never implies unsat."""
    for source,chart,r in frames(g):
        needs = quotient(g,chart,r)
        if not needs:
            continue
        result = line(needs,r) or parity(needs,r)
        if result:
            chosen,method = result
            proof = dict(axes=chart,period=r,representatives=chosen)
            info = dict(rule='rotation',source=source,period=r,groups=len(needs),
                        representatives=len(chosen),proof=proof,**method)
            return replay(g,proof),info
