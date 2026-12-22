"""Find local bounds and compatible simultaneous moves from anonymous edges."""
from collections import defaultdict
from itertools import combinations
from math import comb
from . import focus, operations, partners, requirements, rotation
from .sudoku import bitlist, insert, forms


def distances(h,start):
    """Distances in the parity double cover. State 2*i+p ends at i with parity p."""
    dist = [4*len(h)+1]*(2*len(h))
    queue = [2*start]
    dist[2*start] = 0
    for v in queue:
        for u in h[v//2]:
            w = 2*u+1-(v&1)
            if dist[w]>dist[v]+1:
                dist[w] = dist[v]+1
                queue.append(w)
    return dist


def layers(h):
    """For each edge, union the vertices of all globally shortest odd cycles through it."""
    d = [distances(h,i) for i in range(len(h))]
    girth = min((r[2*i+1] for i,r in enumerate(d)),default=1)
    if girth>len(h):
        return []
    parts = set()
    for i,nb in enumerate(h):
        for j in nb:
            if i<j and d[i][2*j]==girth-1:
                parts.add(tuple(v for v in range(len(h)) if any(
                    d[i][2*v+p]+d[j][2*v+p]==girth-1 for p in (0,1))))
    return sorted(parts)


def bound(n,parts,caps,loss=0):
    """Every independent set pays at least r times on the covered vertices."""
    counts = [0]*n
    for part in parts:
        for v in part:
            counts[v] += 1
    r = min((x for x in counts if x),default=1)
    return counts.count(0)+(sum(c for c,_ in caps)-loss)//r


def states(h,part,c):
    """List a bounded table exactly or return None. Each entry includes its exclusions."""
    if c<0 or c>len(part) or comb(len(part),c)>min(8192,len(h)**2):
        return
    out = []
    for choice in combinations(part,c):
        used = set(choice)
        blocked = {u for v in used for u in h[v]}
        if not used&blocked:
            out.append((used,blocked|(set(part)-used)))
    return out


def compatible(a,b):
    return not (a[0]&b[1] or a[1]&b[0])


def saturation(h,parts,caps):
    """Edges mean that two local maxima cannot both occur."""
    tables = [states(h,p,c) for p,(c,_) in zip(parts,caps)]
    g = [set() for _ in parts]
    for i,j in combinations(range(len(parts)),2):
        a,b = tables[i],tables[j]
        if a is None or b is None:
            continue
        if not any(compatible(x,y) for x in a for y in b):
            g[i].add(j)
            g[j].add(i)
    return g


def components(g):
    return sorted(focus.pieces(g,range(len(g))))


def improved(n,parts,caps,g,high):
    """Use all layers together, or only one interacting component at a time."""
    loss = len(g)-sum(c for c,_ in high)
    best = bound(n,parts,caps,loss)
    for p,(c,_) in zip(components(g),high,strict=True):
        best = min(best,bound(n,[parts[i] for i in p],[caps[i] for i in p],len(p)-c))
    return best


def refute(h,parts,target,capacity):
    if len(parts)<2:
        return
    caps = [capacity(focus.induced(h,p)) for p in parts]
    if bound(len(h),parts,caps)<target:
        return dict(layers=caps)
    g = saturation(h,parts,caps)
    if any(g):
        high = [capacity(focus.induced(g,p)) for p in components(g)]
        if improved(len(h),parts,caps,g,high)<target:
            return dict(layers=caps,saturated=high)
    out = tree(h,parts,exact=True)
    if out is not None and len(out)<target:
        return dict(layers=caps,forest=True)


def check(h,target,record,verified):
    def valid(graph,sets,caps):
        return len(sets)==len(caps) and all(
            type(c)==int and 0<=c<=len(p) and verified(focus.induced(graph,p),c+1,proof)
            for p,(c,proof) in zip(sets,caps))
    parts = layers(h)
    caps = record['layers']
    if not valid(h,parts,caps):
        return False
    if record.get('forest') is True:
        out = tree(h,parts,exact=True)
        return out is not None and len(out)<target
    if 'saturated' in record:
        g = saturation(h,parts,caps)
        high = record['saturated']
        if not valid(g,components(g),high):
            return False
        return improved(len(h),parts,caps,g,high)<target
    return bound(len(h),parts,caps)<target


def assemble(h,parts,capacity):
    """Propose which layers are full, then try the original exact-one pair filter."""
    caps = [capacity(focus.induced(h,p)) for p in parts]
    g = saturation(h,parts,caps)
    full = set()
    for p in components(g):
        c,_ = capacity(focus.induced(g,p))
        options = states(g,p,c)
        if not options:
            return
        full.update(options[0][0])
    tables = []
    groups = []
    for i,(p,(c,_)) in enumerate(zip(parts,caps)):
        entries = states(h,p,c-int(i not in full))
        if not entries or len(tables)+len(entries)>1024:
            return
        groups.append(((1<<len(entries))-1)<<len(tables))
        tables.extend(entries)
    allowed = {}
    for group in groups:
        for bit in bitlist(group):
            entry = tables[bit.bit_length()-1]
            allowed[bit] = bit|sum(1<<j for j,v in enumerate(tables)
                                   if not (group>>j&1) and compatible(entry,v))
    live = sum(groups)
    while True:
        live,allowed = partners.filter_pairs(live,groups,allowed)
        if not live:
            return
        choices = [group&live for group in groups if (group&live).bit_count()>1]
        if not choices:
            return set().union(*(tables[b.bit_length()-1][0] for b in bitlist(live)))
        group = min(choices,key=int.bit_count)
        bit = group&-group
        live &= allowed[bit]
        allowed = {x:y&live for x,y in allowed.items() if x&live}


def forest(nb,pin):
    """Return a parent order after deleting at most one node."""
    parent = {}
    order = []
    for root in range(len(nb)):
        if root==pin or root in parent:
            continue
        parent[root] = None
        todo = [root]
        for i in todo:
            order.append(i)
            for j in sorted(nb[i]):
                if j==pin or j==parent[i]:
                    continue
                if j in parent:
                    return
                parent[j] = i
                todo.append(j)
    return parent,order


def partition(h,parts,exact):
    ids = {i:j for j,p in enumerate(parts) for i in p}
    if len(ids)!=len(h) or len(ids)!=sum(map(len,parts)):
        return
    nb = [{ids[j] for i in p for j in h[i]}-{a} for a,p in enumerate(parts)]
    for pin in [None,*range(len(parts))]:
        plan = forest(nb,pin)
        if plan is not None:
            break
    else:
        return
    parent,order = plan
    options = {}
    for i,part in enumerate(parts):
        if 1<<len(part)<=min(4096,len(h)**2):
            local = [s for k in range(len(part)+1) for s in combinations(part,k)]
        elif exact:
            return
        else:
            local = [()]+[set(part)&h[v] for v in part]
            # Keep only genuine independent sets. Local clocks need not agree
            # on an orientation, since the forest checks all cross edges.
            g = focus.induced(h,part)
            if len(part)%2 and all(len(nb)==2 for nb in g):
                clock = rotation.discover(g)
                if clock:
                    q = clock['modulus']
                    local.extend({part[j] for j,x in enumerate(clock['values'])
                                  if (x-a)%q in range(0,q-1,2)} for a in range(q))
        options[i] = []
        for candidate in local:
            blocked = {u for v in candidate for u in h[v]}
            used = set(candidate)
            if not used&blocked:
                options[i].append((used,blocked))

    best = set()
    for fixed,excluded in options.get(pin,[(set(),set())]):
        out = fixed.copy()
        tables = {}
        for i in reversed(order):
            table = []
            for used,blocked in options[i]:
                if used&excluded:
                    continue
                chosen = used.copy()
                for j in nb[i]-{parent[i],pin}:
                    chosen.update(max((s for s in tables[j] if not blocked&s),key=len))
                table.append(chosen)
            tables[i] = table
            if parent[i] is None:
                out.update(max(table,key=len))
        if len(out)>len(best):
            best = out
    return best


def tree(h,parts,exact=False):
    """Try every layer or one size at a time. Neighborhood shortcuts are witness-only."""
    sizes = sorted(set(map(len,parts)))
    choices = [parts]
    if len(sizes)>1:
        choices.extend([p for p in parts if len(p)==n] for n in sizes)
    found = [partition(h,p,exact) for p in choices]
    return max((s for s in found if s is not None),key=len,default=None)


def gradients(h):
    """The parity kernel identifies edges forced to have the same XOR on all squares."""
    piv = {}
    for a,b in combinations(range(len(h)),2):
        for c,d in combinations(sorted(h[a]&h[b]),2):
            if a<c:
                insert(piv,(1<<(a+1))|(1<<(b+1))|(1<<(c+1))|(1<<(d+1)))
    f = forms(piv,len(h))[1:]
    return [{j:f[i]^f[j] for j in nb} for i,nb in enumerate(h)]


def fold(h,parts):
    """Try folding several directions into a common binary coordinate space."""
    labels = gradients(h)
    groups = set()
    for part in parts:
        p = set(part)
        groups.add(tuple(sorted({labels[i][j] for i in p for j in h[i]&p})))
    if not groups or len(set(map(len,groups)))!=1:
        return
    size = len(next(iter(groups)))
    if size<3 or size-1>2*len(h).bit_length():
        return
    steps = [1<<i for i in range(size-1)]+[(1<<(size-1))-1]
    mapping = {}
    for group in sorted(groups):
        for key,step in zip(group,steps):
            if mapping.setdefault(key,step)!=step:
                return
    value = {}
    for root in range(len(h)):
        if root in value:
            continue
        todo = [root]
        value[root] = 0
        for v in todo:
            for u,key in labels[v].items():
                x = value[v]^mapping.get(key,1)
                if u not in value:
                    value[u] = x
                    todo.append(u)
                elif value[u]!=x:
                    return
    # Preimages of translated step sets. Only nonempty translates matter.
    options = defaultdict(set)
    for v,x in value.items():
        for step in steps:
            options[x^step].add(v)
    return max((s for s in options.values() if all(not (h[i]&s) for i in s)),
               key=len,default=None)


def witness(h,parts,target,capacity):
    for method in (operations.discover,requirements.discover):
        learned = method(h,parts)
        if learned is not None and len(learned[0])>=target:
            return learned[0]
    for method in (rotation.witness,tree,fold,lambda g,p:assemble(g,p,capacity)):
        selected = method(h,parts)
        if selected is not None and len(selected)>=target and all(
                not (h[i]&selected) for i in selected):
            return selected
