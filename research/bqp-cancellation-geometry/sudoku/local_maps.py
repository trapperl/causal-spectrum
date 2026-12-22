"""Discover parity contradictions in arbitrary functions of small blocks."""
from collections import defaultdict
from itertools import combinations,product

from .sudoku import bitlist


def network(rows,excluded):
    """Row-local option names must be globally distinct. Add same-row conflicts."""
    rows = tuple(tuple(sorted(r)) for r in rows)
    bad = {x:set(r)-{x} for r in rows for x in r}
    if len(bad)!=sum(map(len,rows)):
        raise ValueError('repeated option name')
    for x in bad:
        for y in excluded.get(x,()):
            if y in bad and y!=x:
                bad[x].add(y)
                bad[y].add(x)
    return rows,bad


def pinned(rows,bad,x):
    return tuple(tuple(y for y in r if y not in bad[x]) for r in rows)


def blocks(rows,bad,width):
    """All internally compatible tuples. Include empty menus to expose failure."""
    return [(scope,[t for t in product(*(rows[i] for i in scope))
                    if all(y not in bad[x] for x,y in combinations(t,2))])
            for k in range(1,min(width,len(rows))+1)
            for scope in combinations(range(len(rows)),k)]


def components(masks,n):
    """Connected components of a bipartite graph, including isolated vertices."""
    remaining = set(range(len(masks)))
    right = (1<<n)-1
    while remaining:
        i = remaining.pop()
        u,v = 1<<i,masks[i]
        while True:
            more = {k for k in remaining if masks[k]&v}
            if not more:
                break
            for k in more:
                u |= 1<<k
                v |= masks[k]
            remaining -= more
        right &= ~v
        yield u,v
    for y in bitlist(right):
        yield 0,y


def relations(data,bad):
    masks = []
    for scope,table in data:
        conflict = defaultdict(int)
        for j,t in enumerate(table):
            for x in t:
                for y in bad[x]:
                    conflict[y] |= 1<<j
        masks.append(conflict)
    # Prefer genuinely joint transformations over identities on shared rows.
    for overlap in (False,True):
        for i,(scope,table) in enumerate(data):
            for j in range(i):
                other,ts = data[j]
                if bool(set(scope).intersection(other))!=overlap:
                    continue
                full = (1<<len(ts))-1
                edges = []
                for t in table:
                    m = full
                    for x in t:
                        m &= ~masks[j].get(x,0)
                    edges.append(m)
                # All component indicators XOR to the two block totals.
                parts = list(components(edges,len(ts)))
                for a,b in parts[:-1]:
                    yield i,a,j,b


def discover(rows,bad,width=2):
    """Return a checkable list of Boolean functions or None if inconclusive."""
    if type(width)!=int or width<1:
        raise ValueError("positive block width required")
    data = blocks(rows,bad,width)
    starts = []
    offset = 1
    piv = {}
    for i,(_,ts) in enumerate(data):
        if not ts:
            return {'width':width,'empty':i}
        starts.append(offset)
        key = offset+len(ts)-1
        piv[key] = (1|(((1<<len(ts))-1)<<offset),0)
        offset += len(ts)
    records = []
    for i,a,j,b in relations(data,bad):
        row = (a<<starts[i])^(b<<starts[j])
        used = 0
        while row>1 and row.bit_length()-1 in piv:
            old,history = piv[row.bit_length()-1]
            row ^= old
            used ^= history
        if row==0:
            continue
        used ^= 1<<len(records)
        records.append((i,a,j,b))
        if row==1:
            return {'width':width,'links':[records[t.bit_length()-1] for t in bitlist(used)]}
        piv[row.bit_length()-1] = row,used
    return None


def check(rows,bad,proof,max_width=2):
    """Check truth tables and a parity sum without graph search or elimination."""
    w = proof.get('width')
    if type(w)!=int or not 1<=w<=max_width:
        return False
    data = blocks(rows,bad,w)
    if 'empty' in proof:
        i = proof['empty']
        return type(i)==int and 0<=i<len(data) and not data[i][1]
    sums = defaultdict(int)
    for i,a,j,b in proof.get('links',()):
        if not (0<=i<len(data) and 0<=j<len(data) and i!=j):
            return False
        left,right = data[i][1],data[j][1]
        if not 0<=a<1<<len(left) or not 0<=b<1<<len(right):
            return False
        for k,u in enumerate(left):
            for h,v in enumerate(right):
                if (a>>k ^ b>>h)&1 and all(y not in bad[x] for x in u for y in v):
                    return False
        sums[i] ^= a
        sums[j] ^= b
    odd = 0
    for i,m in sums.items():
        if m:
            if m!=(1<<len(data[i][1]))-1:
                return False
            odd ^= 1
    return bool(odd)
