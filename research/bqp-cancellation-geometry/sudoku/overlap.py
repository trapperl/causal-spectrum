"""Overlapping stable-set bounds for signed exact-one systems.

Discovery may use SciPy. Every accepted bound can be checked with Python integers.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import lcm

from .capacity import join_chains
from .squares import canonical


@dataclass
class Model:
    target: int
    weight: tuple
    adj: list
    cliques: tuple


def _conflicts(groups,excluded=()):
    adj = defaultdict(set)
    for g in groups:
        for x in g:
            adj[x].add(-x)
        for x,y in combinations(g,2):
            adj[x].add(y)
            adj[y].add(x)
    for x,y in excluded:
        adj[x].add(y)
        adj[y].add(x)
    return adj


def _model(rows,adj,buckets):
    """One bit per verified clique. Its coefficient covers every member's demand."""
    freq = Counter(x for g in rows for x in g)
    weight = tuple(max(freq[x] for x in b) for b in buckets)
    out = [set() for _ in buckets]
    owner = {x:i for i,b in enumerate(buckets) for x in b}
    for i,b in enumerate(buckets):
        if any(not b-{x} <= adj[x] for x in b):
            raise ValueError('invalid bucket')
        candidates = {owner[y] for y in adj[min(b)] if y in owner and owner[y]>i}
        for j in candidates:
            if all(buckets[j]<=adj[x] for x in b):
                out[i].add(j)
                out[j].add(i)
    # Keep full exact-one inequalities when all their buckets are mutually exclusive.
    cliques = set()
    for g in rows:
        t = tuple(sorted({owner[x] for x in g}))
        if len(t)>2 and all(y in out[x] for x,y in combinations(t,2)):
            cliques.add(t)
    return Model(len(rows),weight,out,tuple(sorted(cliques)))


def _buckets(rows,adj):
    # Match alternatives in different rows by their conflicts outside both rows.
    # Similarity only proposes merges. Membership in a true clique is mandatory.
    members = [set(g) for g in rows]
    active = set().union(*members)
    blocked = {x:adj[x]&active for x in active}
    own = {x:set() for x in active}
    for g in members:
        for x in g:
            own[x].update(g)
    same = {x:set() for x in active}
    for x in active:
        for y in blocked[x]:
            if x<y and y not in own[x] and (blocked[x]^blocked[y]) <= own[x]|own[y]:
                same[x].add(y)
                same[y].add(x)
    unseen = active.copy()
    result = []
    for seed in sorted(active):
        if seed not in unseen:
            continue
        unseen.remove(seed)
        part = {seed}
        stack = [seed]
        while stack:
            for y in same[stack.pop()]:
                if y in unseen:
                    unseen.remove(y)
                    part.add(y)
                    stack.append(y)
        if all(part-{x} <= blocked[x] for x in part):
            result.append(part)
        else:
            result.extend({x} for x in sorted(part))
    return result


def guarded(groups):
    """Read only the signed equations. No switch location, graph or labels supplied."""
    joined = canonical(join_chains(groups))
    uses = defaultdict(list)
    adj = _conflicts(joined)
    for g in joined:
        if len(g)>=4 and len(set(g))==len(g):
            for x in g:
                uses[x].append(g)
    for guard,gs in sorted(uses.items()):
        if len(gs)<2:
            continue
        rows = [tuple(y for y in g if y!=guard) for g in gs]
        yield guard,_model(rows,adj,_buckets(rows,adj))


def ordinary(groups,extra):
    # An ordinary placement can meet several requirements at once.
    rows = canonical(groups)
    ids = sorted(set().union(*rows))
    return ids,_model(rows,_conflicts(rows,extra),[{x} for x in ids])


def assume(model,index):
    """Add the singleton demand x=1 to the objective, preserving all conflicts."""
    w = list(model.weight)
    w[index] += 1
    return Model(model.target+1,tuple(w),model.adj,model.cliques)


def shortest(model,cycle_edges=None):
    """Count all shortest odd cycles by sharing prefixes in a two-layer BFS."""
    n = len(model.weight)
    if cycle_edges is not None:
        cycle_edges.clear()
    best = 2*n+1
    hits = [0]*n
    for start in range(n):
        dist = [-1]*(2*n)
        count = [0]*(2*n)
        dist[start] = 0
        count[start] = 1
        todo = deque([start])
        stop = best
        while todo:
            v = todo.popleft()
            if dist[v]>=stop:
                break
            offset = n if v<n else 0
            for y in model.adj[v%n]:
                z = y+offset
                if dist[z]<0:
                    dist[z] = dist[v]+1
                    todo.append(z)
                    if z==start+n:
                        stop = dist[z]
                if dist[z]==dist[v]+1:
                    count[z] += count[v]
        d = dist[start+n]
        if d<0 or d>best:
            continue
        if d<best:
            best,hits = d,[0]*n
            if cycle_edges is not None:
                cycle_edges.clear()
        if cycle_edges is not None:
            cycle_edges.update((start,y) for y in model.adj[start]
                               if start<y and dist[y]==best-1)
        hits[start] = count[start+n]
    if not any(hits):
        return None
    # Two directions for each undirected simple cycle through this vertex.
    cover = tuple(x//2 for x in hits)
    cycles = sum(cover)//best
    return best,cycles,cover


def direct(model):
    facts = shortest(model)
    if facts is None:
        return None
    g,number,cover = facts
    factor = min(Fraction(a,b) for a,b in zip(cover,model.weight))
    cost = number*(g//2)
    if factor*model.target>cost:
        return ['shortest',g,number,list(cover)]


def _violated(model,x):
    """A minimum-length odd closed walk per root, using slack as length."""
    from heapq import heappop,heappush
    n = len(x)
    lengths = [[(j,max(0.,1.-x[i]-x[j])) for j in sorted(row)]
               for i,row in enumerate(model.adj)]
    found = set()
    for root in range(n):
        dist = [1.]*(2*n)
        pred = [-1]*(2*n)
        dist[root] = 0.
        todo = [(0.,root)]
        while todo:
            cost,i = heappop(todo)
            if cost>dist[i]:
                continue
            if i==root+n:
                path = []
                while i!=root:
                    path.append(i%n)
                    i = pred[i]
                # Odd closed walks with repeats are valid, counting multiplicity.
                key = tuple(sorted(path))
                if key not in found:
                    found.add(key)
                    yield tuple(path)
                break
            offset = n if i<n else 0
            for j,w in lengths[i%n]:
                k = j+offset
                if cost+w<dist[k]-1e-9:
                    dist[k] = cost+w
                    pred[k] = i
                    heappush(todo,(cost+w,k))


def _pack(model,rows,multipliers):
    """Turn a floating dual into a sufficient integer bound, charging all deficits."""
    for limit in (64,4096,1000000):
        terms = [(i,Fraction(float(w)).limit_denominator(limit))
                 for i,w in enumerate(multipliers) if w>1e-10]
        scale = lcm(*(a.denominator for _,a in terms))
        if scale.bit_length()>512:
            continue
        used = [0]*len(model.weight)
        proof = []
        for i,w in terms:
            a = int(w*scale)
            if a:
                kind,vs = rows[i]
                proof.append([a,kind,list(vs)])
                for v in vs:
                    used[v] += a
        for v,b in enumerate(model.weight):
            if scale*b>used[v]:
                proof.append([scale*b-used[v],'clique',[v]])
        cert = ['weighted',scale,proof]
        if verify(model,cert):
            return cert


def discover(model,rounds=12,prefer_shared=True):
    if prefer_shared:
        simple = direct(model)
        if simple:
            return simple
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    n = len(model.weight)
    rows = [('clique',(i,)) for i in range(n)]
    rows += [('clique',(i,j)) for i,g in enumerate(model.adj) for j in sorted(g) if i<j]
    rows += [('clique',c) for c in model.cliques]
    seen = set()
    for step in range(rounds+1):
        r,c = zip(*((i,v) for i,(_,vs) in enumerate(rows) for v in vs))
        a = coo_matrix(([1.]*len(r),(r,c)),shape=(len(rows),n)).tocsr()
        b = [1 if k=='clique' else len(vs)//2 for k,vs in rows]
        fit = linprog([-w for w in model.weight],A_ub=a,b_ub=b,method='highs')
        if not fit.success:
            return None
        if -fit.fun<model.target-1e-8:
            return _pack(model,rows,-fit.ineqlin.marginals)
        if step==rounds:
            break
        old = len(rows)
        for path in _violated(model,fit.x.tolist()):
            key = tuple(sorted(path))
            if key not in seen:
                rows.append(('odd',path))
                seen.add(key)
        if len(rows)==old:
            break
    return None


def verify(model,cert):
    """Integer-only replay. The model must be rebuilt from the puzzle by the caller."""
    if not cert:
        return False
    if cert[0]=='shortest':
        return cert==direct(model)
    if cert[0]=='peel':
        return cert==peel(model)
    if cert[0]=='balanced':
        return cert==balanced(model)
    if cert[0]!='weighted' or len(cert)!=3:
        return False
    _,scale,terms = cert
    if type(scale) is not int or scale<1:
        return False
    used = [0]*len(model.weight)
    total = 0
    for amount,kind,vs in terms:
        if type(amount) is not int or amount<=0 or not vs:
            return False
        if any(type(x) is not int or not 0<=x<len(used) for x in vs):
            return False
        if kind=='clique':
            if any(y not in model.adj[x] for x,y in combinations(vs,2)):
                return False
            total += amount
        elif kind=='odd':
            if len(vs)<3 or len(vs)%2==0 or any(vs[i-1] not in model.adj[v] for i,v in enumerate(vs)):
                return False
            total += amount*(len(vs)//2)
        else:
            return False
        for v in vs:
            used[v] += amount
    return total<scale*model.target and all(a>=scale*b for a,b in zip(used,model.weight))


def residual(model,v):
    """If bucket v is occupied, only its non-neighbors remain available."""
    keep = [i for i in range(len(model.weight)) if i!=v and i not in model.adj[v]]
    return induced(model,keep,model.target-model.weight[v])


def induced(model,keep,target):
    ids = {x:i for i,x in enumerate(keep)}
    adj = [{ids[y] for y in model.adj[x] if y in ids} for x in keep]
    groups = [tuple(ids[y] for y in g if y in ids) for g in model.cliques]
    return Model(target,tuple(model.weight[i] for i in keep),
                 adj,tuple(g for g in groups if len(g)>2))


def conditioned(model,limit=48,numeric=True):
    """One level only. Refute every possible occupied bucket, with no nesting."""
    n = len(model.weight)
    if not 0<n<=limit:
        return None
    proofs = []
    for v in range(n):
        sub = residual(model,v)
        if sub.target<=0:
            return None
        if sum(sub.weight)<sub.target:
            cert = ['weighted',1,[[w,'clique',[i]] for i,w in enumerate(sub.weight)]]
        else:
            cert = direct(sub) or balanced(sub)
            if not cert and numeric:
                cert = discover(sub,prefer_shared=False)
        if not cert:
            return None
        proofs.append(cert)
    return ['conditional',proofs]


def check(model,certificate):
    if certificate and certificate[0] in ('parts','lines'):
        parts = regions(model) if certificate[0]=='parts' else line_models(model)
        if len(parts)<2 or len(certificate)!=2 or len(parts)!=len(certificate[1]):
            return False
        return all(c and c[0] not in ('parts','lines') and check(part,c)
                   for part,c in zip(parts,certificate[1]))
    if not certificate or certificate[0]!='conditional':
        return verify(model,certificate)
    if len(certificate)!=2 or len(certificate[1])!=len(model.weight) or model.target<=0:
        return False
    return all(verify(residual(model,v),c) for v,c in enumerate(certificate[1]))


def balanced(model):
    """Supplement shortest cycles by edges, then pay remaining deficits singly."""
    facts = shortest(model)
    if not facts:
        return None
    g,count,cover = facts
    scale = max((c+w-1)//w for c,w in zip(cover,model.weight))
    need = [scale*w-c for c,w in zip(cover,model.weight)]
    cost = count*(g//2)
    pairs = []
    for i,row in enumerate(model.adj):
        for j in sorted(row):
            a = min(need[i],need[j])
            if a:
                need[i] -= a
                need[j] -= a
                cost += a
                pairs.append([i,j,a])
    cost += sum(need)
    if cost<scale*model.target:
        return ['balanced',g,count,list(cover),scale,pairs,need,cost]


def regions(model):
    """Reconnect only along shortest odd cycles. Retain every internal conflict."""
    edges = set()
    if not shortest(model,edges):
        return []
    adj = [set() for _ in model.weight]
    for i,j in edges:
        adj[i].add(j)
        adj[j].add(i)
    seen = set()
    groups = []
    for i in range(len(adj)):
        if i in seen:
            continue
        stack = [i]
        seen.add(i)
        group = []
        while stack:
            v = stack.pop()
            group.append(v)
            for j in adj[v]-seen:
                seen.add(j)
                stack.append(j)
        groups.append(sorted(group))
    t = (model.target+len(groups)-1)//len(groups)
    return [induced(model,g,t) for g in groups]


def by_region(model):
    parts = regions(model)
    if len(parts)<2:
        return None
    certs = []
    for part in parts:
        proof = direct(part) or balanced(part) or conditioned(part,numeric=False)
        if not proof:
            return None
        certs.append(proof)
    return ['parts',certs]


def counting(model):
    """Exact discovery without an optimizer or recursive search."""
    return (direct(model) or balanced(model) or peel(model) or by_region(model)
            or by_lines(model) or conditioned(model,numeric=False))


def peel(model):
    """Bound the union of shortest odd cycles, then repeat on untouched vertices."""
    left = model
    proof = []
    total = 0
    while left.weight:
        facts = shortest(left)
        if not facts:
            total += sum(left.weight)
            break
        g,count,cover = facts
        factor = min(Fraction(c,w) for c,w in zip(cover,left.weight) if c)
        bound = (count*(g//2))//factor
        total += bound
        proof.append([g,count,list(cover),bound])
        keep = [i for i,c in enumerate(cover) if not c]
        left = induced(left,keep,model.target-total)
    if total<model.target:
        return ['peel',proof,total]


def cycle_groups(model):
    """Connect edges that lie on a common shortest odd cycle, using path DAGs."""
    n = len(model.weight)
    edges = set()
    facts = shortest(model,edges)
    if not facts:
        return []
    g = facts[0]
    links = {e:set() for e in edges}
    for i in range(n):
        ends = [j for j in model.adj[i] if (i,j) in edges]
        if not ends:
            continue
        dist = [-1]*(2*n)
        dist[i] = 0
        pred = [[] for _ in dist]
        queue = deque([i])
        while queue:
            u = queue.popleft()
            if dist[u]>=g-1:
                break
            for v in model.adj[u%n]:
                y = v+(n if u<n else 0)
                if dist[y]<0:
                    dist[y] = dist[u]+1
                    queue.append(y)
                if dist[y]==dist[u]+1:
                    pred[y].append(u)
        for j in ends:
            root = (i,j)
            stack = [j]
            seen = {j}
            while stack:
                v = stack.pop()
                for u in pred[v]:
                    e = tuple(sorted((u%n,v%n)))
                    links[root].add(e)
                    links[e].add(root)
                    if u not in seen:
                        seen.add(u)
                        stack.append(u)
    groups = []
    done = set()
    for e in sorted(edges):
        if e in done:
            continue
        stack = [e]
        done.add(e)
        members = set()
        while stack:
            a = stack.pop()
            members.update(a)
            for b in links[a]-done:
                stack.append(b)
                done.add(b)
        groups.append(sorted(members))
    return groups


def line_models(model):
    groups = cycle_groups(model)
    if len(groups)<2:
        return []
    hits = Counter(v for group in groups for v in group)
    h = min(hits[i] for i in range(len(model.weight)))
    if h==0:
        return []
    t = (model.target*h+len(groups)-1)//len(groups)
    return [induced(model,g,t) for g in groups]


def by_lines(model):
    groups = line_models(model)
    if not groups:
        return None
    proofs = []
    for group in groups:
        c = direct(group) or balanced(group) or conditioned(group,numeric=False)
        if not c:
            return None
        proofs.append(c)
    return ['lines',proofs]
