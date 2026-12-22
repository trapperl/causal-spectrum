"""Replace a matched region by an edge, or certify a square obstruction."""
from collections import Counter
from itertools import islice
from math import gcd

from bqp_experiment_v5 import binary_kernel
from . import borrow,postpone,squares,tight


def regions(rows,bad):
    """Split on edges whose conflicts are bijections, then check the coordinates."""
    adj = borrow.adjacency(rows,bad)
    links = [set() for _ in rows]
    menus = list(map(set,rows))
    for i,r in enumerate(rows):
        if len(r)<3:
            continue
        for j in adj[i]:
            if j<i or len(rows[j])!=len(r):
                continue
            if (all(len(bad[x]&menus[j])==1 for x in r) and
                    all(len(bad[y]&menus[i])==1 for y in rows[j])):
                links[i].add(j)
                links[j].add(i)
    seen = set()
    for root,r in enumerate(rows):
        if root in seen or not links[root]:
            continue
        table = {root:tuple(r)}
        todo = [root]
        good = True
        while todo:
            i = todo.pop()
            for j in sorted(links[i]):
                order = tuple(next(iter(bad[x]&menus[j])) for x in table[i])
                if j in table:
                    if table[j]!=order:
                        good = False
                else:
                    table[j] = order
                    todo.append(j)
        seen.update(table)
        if not good:
            continue
        ids = sorted(table)
        # Every internal conflict must be accounted for. Only an edge of
        # the retained interface may interact with the rest of the instance.
        if any(adj[i].intersection(table)!=links[i] for i in ids):
            continue
        ports = [i for i in ids if adj[i]-links[i]]
        index = {i:j for j,i in enumerate(ids)}
        graph = [{index[j] for j in links[i]} for i in ids]
        yield ids,[table[i] for i in ids],graph,[index[i] for i in ports]


def edge(graph,ports):
    if len(ports)>2:
        return None
    a = ports[0] if ports else 0
    b = ports[1] if len(ports)==2 else min(graph[a])
    if b in graph[a]:
        return a,b


def positive(graph,k):
    """An exact sufficient test. Never use failure of this check as evidence."""
    n = len(graph)
    degree = sum(map(len,graph))
    scale = gcd(degree,n*(k-1))
    # The conservative Schur test works in units of 2^-40. Keep
    # cumulative rounding loss below 1/8 in the normalized matrix.
    amplify = 1+((n*n)>>36)
    a = [[0]*n for _ in graph]
    for i,nb in enumerate(graph):
        a[i][i] = amplify*(degree//scale)
        for j in nb:
            a[i][j] = amplify*(n*(k-1)//scale)
    return squares.positive(a)


def pools(graph,k):
    """Produce coarse partitions, without committing to any within-pool label."""
    n = len(graph)
    if k==3:
        for root in range(n):
            chosen = {root}
            for i in range(n):
                if not graph[i]&chosen:
                    chosen.add(i)
            yield [int(i not in chosen) for i in range(n)]
        return
    # Distance parity always recognizes a connected bipartite region.
    for root in range(n):
        side = [-1]*n
        side[root] = 0
        todo = [root]
        for i in todo:
            for j in sorted(graph[i]):
                if side[j]<0:
                    side[j] = 1-side[i]
                    todo.append(j)
        yield side.copy()
        # Each strict move increases the number of crossing edges.
        while True:
            moves = [i for i,nb in enumerate(graph)
                     if 2*sum(side[i]==side[j] for j in nb)>len(nb)]
            if not moves:
                break
            side[moves[0]] ^= 1
        yield side


def template(graph,k,limit=64):
    """Use the binary kernel to coordinate all rows on the same side at once."""
    n = len(graph)
    for bits in islice(pools(graph,k),limit):
        one = 1<<n
        eqs = [one^(1<<i)^(1<<j) for i,nb in enumerate(graph)
               for j in nb if i<j and bits[i]==bits[j]]
        # The extra bit supplies the affine constant.
        v = next((v for v in binary_kernel(eqs,2*one-1) if v&one),None)
        if v is not None:
            return [(k-2+(v>>i&1) if s else (v>>i&1)%(k-2))
                    for i,s in enumerate(bits)]


def verify(graph,k,pattern):
    if len(pattern)!=len(graph) or any(type(x)!=int or not 0<=x<k for x in pattern):
        raise ValueError('bad template labels')
    if any(pattern[i]==pattern[j] for i,nb in enumerate(graph) for j in nb):
        raise ValueError('conflicting outputs')


def restore(table,anchor,pattern,x,y):
    """Transport the template along the two actual inputs. Keep both fixed."""
    a,b = anchor
    k = len(table[0])
    src = pattern[a],pattern[b]
    dst = table[a].index(x),table[b].index(y)
    if dst[0]==dst[1]:
        raise ValueError('invalid interface')
    def order(pair):
        return (*pair,*(c for c in range(k) if c not in pair))
    rename = dict(zip(order(src),order(dst)))
    return tuple(r[rename[c]] for r,c in zip(table,pattern))


def project(rows,bad,records):
    """Prove extension for every possible retained pair before deleting any row."""
    available = {ids[0]:(ids,t,g,p) for ids,t,g,p in regions(rows,bad)}
    removed = set()
    lifts = []
    for root,pattern in records:
        if root not in available:
            raise ValueError('unknown or repeated region')
        ids,t,g,p = available.pop(root)
        ab = edge(g,p)
        if not ab or len(ids)<=2:
            raise ValueError('unsafe interface')
        verify(g,len(t[0]),pattern)
        i,j = (ids[a] for a in ab)
        for x in rows[i]:
            for y in rows[j]:
                if y not in bad[x]:
                    out = restore(t,ab,pattern,x,y)
                    if (out[ab[0]]!=x or out[ab[1]]!=y or
                            any(out[b] in bad[out[a]] for a,nb in enumerate(g) for b in nb)):
                        raise ValueError('bad extension')
        removed.update(set(ids)-{i,j})
        lifts.append((i,j,ids,t,ab,pattern))
    keep = [i for i in range(len(rows)) if i not in removed]
    def lift(choice):
        result = dict(zip(keep,choice,strict=True))
        for i,j,ids,t,ab,pattern in lifts:
            result.update(zip(ids,restore(t,ab,pattern,result[i],result[j]),strict=True))
        out = tuple(result[i] for i in range(len(rows)))
        if not borrow.valid(rows,bad,out):
            raise ValueError('bad lift')
        return out
    return tuple(rows[i] for i in keep),keep,lift


def discover(rows,bad):
    records = []
    for ids,t,g,p in regions(rows,bad):
        k = len(t[0])
        ab = edge(g,p)
        if len(ids)<=2:
            continue
        dense = sum(map(len,g))>=8*len(g)
        # Check one cheap partition before a dense matrix. On sparse graphs
        # try the entire candidate budget before spending cubic work.
        can_map = ab and k in (3,4)
        pattern = template(g,k,1 if dense else 64) if can_map else None
        if pattern is None:
            if positive(g,k):
                return {'square':ids[0]}
            if dense and can_map:
                pattern = template(g,k)
        if pattern is not None:
            records.append((ids[0],pattern))
    return {'maps':records}


def stalled(rows,bad):
    """Skip expensive older tests where borrow.md sections 5 and 6 prove failure."""
    for ids,t,g,p in regions(rows,bad):
        if len(ids)!=len(rows) or len(t[0])<4 or min(map(len,g))<3:
            return False
        for i,nb in enumerate(g):
            seen = set(nb)
            for j in nb:
                other = g[j]-{i}
                if seen&other:
                    return False
                seen.update(other)
        return True
    return False


def finish(rows,bad,record,*,checking,reduce=True,parity=True):
    if 'square' in record:
        if checking and not any(ids[0]==record['square'] and positive(g,len(t[0]))
                                for ids,t,g,p in regions(rows,bad)):
            raise ValueError('unverified square refutation')
        return 'unsat',None
    small,keep,lift = project(rows,bad,record['maps'])
    if record['maps']:
        bits,groups,allowed = borrow.packed(small,bad)
        chosen = postpone.reduce_network(groups,allowed,Counter())
        if chosen is False:
            return 'unsat',None
        if chosen is not None:
            choice = tuple(next(x for x in r if bits[x]&chosen) for r in small)
            return 'sat',lift(choice)
    if stalled(small,bad):
        return 'unknown',None
    if checking:
        status,choice = borrow.replay(small,bad,record['rest'])
    else:
        status,choice,record['rest'] = borrow.solve(small,bad,reduce=reduce,parity=parity)
    return status,lift(choice) if status=='sat' else None


def solve(rows,bad,*,reduce=True,parity=True):
    record = discover(rows,bad)
    result = finish(rows,bad,record,checking=False,reduce=reduce,parity=parity)
    return *result,{'phase':record}


def replay(rows,bad,cert):
    return finish(rows,bad,cert['phase'],checking=True)


def deductions(equations):
    first = tight.deductions(equations)
    return first if first[0] else borrow.signed(equations,engine=solve)


def construct(equations):
    return borrow.signed(equations,witness=True,engine=solve)
