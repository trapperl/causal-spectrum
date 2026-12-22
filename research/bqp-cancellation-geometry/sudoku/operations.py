"""Synthesize a binary table from the conflict relation and check both arguments."""
from collections import Counter, deque
from itertools import combinations, product
from . import bands, focus, map_search, partners
from .sudoku import bitlist


def verifies(g,table):
    """A move along an edge in either argument must produce an edge."""
    n = len(g)
    return (len(table)==n and all(len(row)==n and all(
        type(x)==int and 0<=x<n for x in row) for row in table)
        and all(table[i][k] in g[table[j][k]] and table[k][i] in g[table[k][j]]
                for i,nb in enumerate(g) for j in nb if i<j for k in range(n)))


def properties(t):
    """Describe the result after synthesis. These tests are not search constraints."""
    n = len(t)
    ids = range(n)
    unit = next((i for i in ids if all(t[i][j]==t[j][i]==j for j in ids)),None)
    latin = all(len(set(r))==n for r in (*t,*zip(*t)))
    assoc = all(t[t[i][j]][k]==t[i][t[j][k]] for i,j,k in product(ids,repeat=3))
    comm = all(t[i][j]==t[j][i] for i,j in combinations(ids,2))
    orders = []
    if unit is not None and latin and assoc:
        for i in ids:
            x = i
            size = 1
            while x!=unit:
                x = t[x][i]
                size += 1
            orders.append(size)
    return dict(identity=unit,latin=latin,associative=assoc,commutative=comm,
                image=len(set().union(*map(set,t))),orders=sorted(orders))


def maps(g,other):
    """List isomorphisms distinguished by at most two marked points."""
    n = len(g)
    a,b = dict(enumerate(g)),dict(enumerate(other))
    base = dict.fromkeys(a,0)
    x = max(range(1,n),key=lambda i:len(g[0]&g[i]))
    for y in range(n):
        first = map_search.refine(a,b,*map_search.force(base,base,0,y))
        if first is None:
            continue
        left,right = first
        for z in range(n):
            if right[z]!=left[x] or len(other[y]&other[z])!=len(g[0]&g[x]):
                continue
            pair = map_search.refine(a,b,*map_search.force(left,right,x,z))
            if pair is None:
                continue
            l,r = pair
            if len(set(l.values()))!=n:
                continue
            inverse = {v:i for i,v in r.items()}
            perm = tuple(inverse[l[i]] for i in range(n))
            if all({perm[j] for j in nb}==other[perm[i]] for i,nb in enumerate(g)):
                yield perm


def row_table(g):
    """A compatible set of row maps can itself be indexed by the input graph."""
    n = len(g)
    rows = list(maps(g,g))
    if len(rows)<n:
        return
    adj = [set() for _ in rows]
    for i,j in combinations(range(len(rows)),2):
        if all(y in g[x] for x,y in zip(rows[i],rows[j])):
            adj[i].add(j)
            adj[j].add(i)
    for part in focus.pieces(adj,range(len(rows))):
        if len(part)!=n:
            continue
        for k in range(n):
            index = {rows[i][k]:i for i in part}
            if len(index)==n:
                t = [rows[index[i]] for i in range(n)]
                if verifies(g,t):
                    return t


def pair_reduce(g,adj,dom,active):
    """Reuse the exact-one pair filter on residual table entries."""
    units = {i:0 for i in active}
    names = []
    for i in active:
        for b in bitlist(dom[i]):
            units[i] |= 1<<len(names)
            names.append((i,b.bit_length()-1))
    allowed = {}
    for k,(i,x) in enumerate(names):
        allowed[1<<k] = (1<<k)|sum(1<<l for l,(j,y) in enumerate(names)
                                  if j!=i and (j not in adj[i] or y in g[x]))
    live,_ = partners.filter_pairs((1<<len(names))-1,list(units.values()),allowed)
    if not live:
        return False
    for i,unit in units.items():
        dom[i] = sum(1<<names[b.bit_length()-1][1] for b in bitlist(unit&live))
    return True


def blank(g,budget=128):
    """A bounded search over all binary functions, with no pinned cells or named laws."""
    n = len(g)
    adj = [{x*n+j for x in g[i]}|{i*n+y for y in g[j]}
           for i,j in product(range(n),repeat=2)]
    status,vals,used = entries(adj,g,budget)
    if vals is None:
        return status,None,used
    t = [tuple(vals[i:i+n]) for i in range(0,n*n,n)]
    if not verifies(g,t):
        raise ArithmeticError('invalid operation')
    return status,t,used


def entries(adj,g,budget):
    """Map a graph of unknown table cells into the output graph."""
    n = len(g)
    nb = [sum(1<<v for v in row) for row in g]
    stack = [([(1<<n)-1]*len(adj),range(len(adj)))]
    used = 0
    while stack and used<budget:
        used += 1
        dom,seed = stack.pop()
        todo = deque(seed)
        while todo:
            x = todo.popleft()
            ok = 0
            for bit in bitlist(dom[x]):
                ok |= nb[bit.bit_length()-1]
            for y in adj[x]:
                if dom[y]&~ok:
                    dom[y] &= ok
                    todo.append(y)
            if not dom[x]:
                break
        if not all(dom):
            continue
        active = [i for i,v in enumerate(dom) if v.bit_count()>1]
        if active and sum(dom[i].bit_count() for i in active)<=128:
            if not pair_reduce(g,adj,dom,active):
                continue
            active = [i for i in active if dom[i].bit_count()>1]
        if not active:
            vals = [v.bit_length()-1 for v in dom]
            if any(vals[y] not in g[vals[x]] for x,row in enumerate(adj) for y in row):
                raise ArithmeticError('invalid image')
            return 'found',vals,used
        x = min(active,key=lambda i:(dom[i].bit_count(),
                    -sum(dom[j].bit_count()==1 for j in adj[i])))
        for bit in reversed(list(bitlist(dom[x]))):
            trial = dom.copy()
            trial[x] = bit
            stack.append((trial,[x]))
    return ('unknown' if stack else 'impossible'),None,used


def synthesize(g,budget=128):
    if len(g)<2:
        raise ValueError('need at least two symbols')
    t = row_table(g)
    if t is not None:
        return 'maps',t
    status,t,_ = blank(g,budget)
    return ('entries' if t is not None else status),t


def matching_bound(g):
    """After one inclusion, map each remaining vertex injectively to a neighbor."""
    best = 0
    for i,nb in enumerate(g):
        rest = [j for j in range(len(g)) if j!=i and j not in nb]
        h = focus.induced(g,rest)
        try:
            perm = bands.matching(h)
        except ArithmeticError:
            return
        if sorted(perm)!=list(range(len(h))) or any(v not in h[j] for j,v in enumerate(perm)):
            raise ArithmeticError('bad matching')
        best = max(best,1+len(h)//2)
    return best


def project(h,part):
    """Find the unique nearest point in one layer by simultaneous breadth-first search."""
    label = [None]*len(h)
    dist = [-1]*len(h)
    todo = list(part)
    for a,i in enumerate(part):
        label[i],dist[i] = a,0
    for i in todo:
        for j in h[i]:
            if dist[j]<0:
                label[j],dist[j] = label[i],dist[i]+1
                todo.append(j)
            elif dist[j]==dist[i]+1 and label[j]!=label[i]:
                return
    if len(todo)==len(h):
        return label


def chart(h,parts):
    """Recover an unnamed Cartesian power and verify all its edges in both directions."""
    rooted = [p for p in parts if 0 in p]
    d = len(rooted)
    if d<2 or d>len(h).bit_length():
        return
    n = len(rooted[0])
    if n<2 or n**d!=len(h) or any(len(p)!=n for p in rooted):
        return
    g = focus.induced(h,rooted[0])
    columns = []
    for p in rooted:
        labels = project(h,p)
        if labels is None:
            return
        other = focus.induced(h,p)
        perm = tuple(range(n)) if g==other else next(maps(other,g),None)
        if perm is None:
            a,b = dict(enumerate(other)),dict(enumerate(g))
            base = dict.fromkeys(a,0)
            guess = map_search.propose(a,b,base,base,Counter(),96)
            if guess is None:
                return
            perm = tuple(guess[j] for j in range(n))
        columns.append([perm[x] for x in labels])
    coords = list(zip(*columns))
    if not valid_chart(h,g,coords):
        return
    return g,coords


def valid_chart(h,g,coords):
    n = len(g)
    if not coords or n<2 or len(coords)!=len(h):
        return False
    d = len(coords[0])
    if (not 2<=d<=len(h).bit_length() or n**d!=len(h) or
            any(len(row)!=d or any(type(i)!=int or not 0<=i<n for i in row) for row in coords)):
        return False
    index = {tuple(row):v for v,row in enumerate(coords)}
    if len(index)!=len(h):
        return False
    for i,row in enumerate(coords):
        x = tuple(row)
        if {index[x[:j]+(v,)+x[j+1:]] for j,u in enumerate(x) for v in g[u]}!=h[i]:
            return False
    return True


def fold(t,coords):
    values = []
    for row in coords:
        x = row[0]
        for y in row[1:]:
            x = t[x][y]
        values.append(x)
    return values


def proposals(g,values):
    """Independent sets on the smaller graph, with actual multiplicities as weights."""
    weight = Counter(values)
    for i,nb in enumerate(g):
        if all(not g[v]&nb for v in nb):
            yield set(nb)
        out = {i}
        candidates = set(range(len(g)))-nb-out
        while candidates:
            v = min(candidates,key=lambda j:(len(g[j]&candidates),-weight[j],j))
            out.add(v)
            candidates -= g[v]|{v}
        yield out


def replay(h,cert):
    base = cert['base']
    if len(set(base))!=len(base) or any(type(i)!=int or not 0<=i<len(h) for i in base):
        raise ValueError('invalid layer')
    g = focus.induced(h,base)
    t,coords,keep = cert['table'],cert['coords'],set(cert['keep'])
    if (not valid_chart(h,g,coords) or not verifies(g,t)
            or any(type(v)!=int or not 0<=v<len(g) or g[v]&keep for v in keep)):
        raise ValueError('invalid operation certificate')
    answer = {i for i,x in enumerate(fold(t,coords)) if x in keep}
    if any(h[i]&answer for i in answer):
        raise ValueError('conflicting selection')
    return answer


def discover(h,parts):
    data = chart(h,parts)
    if data is None:
        return
    g,coords = data
    method,t = synthesize(g)
    if t is None:
        return
    vals = fold(t,coords)
    counts = Counter(vals)
    keep = max(proposals(g,vals),key=lambda s:sum(counts[i] for i in s))
    cert = dict(base=list(next(p for p in parts if 0 in p)),coords=coords,
                table=t,keep=sorted(keep))
    return replay(h,cert),cert


def decode(t):
    """Ask the old integer learner whether the finished table has additive coordinates."""
    from .invent_integer import invariants
    n = len(t)
    unit = properties(t)['identity']
    if unit is None:
        return
    data = tuple((i,j,t[i][j]) for i,j in product(range(n),repeat=2))
    keys,laws = invariants((n,n,n),data)
    coords = [() for _ in t]
    moduli = []
    for m,coeff in sorted(laws,reverse=True):
        if not m:
            continue
        f = [0]*n
        for (col,x),a in zip(keys,coeff[1:],strict=True):
            if col==2:
                f[x] = a
        f = [(v-f[unit])%m for v in f]
        if not all((f[x]+f[y]-f[z])%m==0 for x,y,z in data):
            continue
        updated = [row+(v,) for row,v in zip(coords,f)]
        if len(set(updated))>len(set(coords)):
            moduli.append(m)
            coords = updated
            if len(set(coords))==n:
                return moduli,coords
