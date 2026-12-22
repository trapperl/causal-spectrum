"""Infer relations between palettes from the four regions of a pair of sets."""
from collections import Counter
from functools import lru_cache
from itertools import combinations,product
from math import prod

from . import bands,partners


# Bits indicate nonempty regions in order ++, +-, -+, --.
# Each side of the reference cut is nonempty, as is each side of its partner.
TYPES = tuple(t for t in range(16) if t&3 and t&12 and t&5 and t&10)


def observed(a,b):
    return sum(1<<(2*i+j) for i,j in product(range(2),repeat=2) if a[i]&b[j])


def capacity(t,k,size):
    """How many actual sets have this type relative to a fixed reference set?"""
    return prod((1<<n)-2 if t&mask==mask else 1
                for n,mask in ((size,3),(k-size,12)))


def hall(wants,k,size):
    """All supported types in the relaxation where the other sets must differ."""
    caps = [capacity(t,k,size) for t in TYPES]
    menus = [sum(1<<i for i,t in enumerate(TYPES) if caps[i] and t&w==w)
             for w in wants]
    if not all(menus):
        return
    # A tight set of types exhausts its slots. This also finds every unsupported
    # edge, since pinning a choice can lower any neighborhood capacity by just one.
    keep = menus.copy()
    for subset in range(1,1<<len(TYPES)):
        room = sum(caps[i] for i in range(len(TYPES)) if subset>>i&1)
        if room>len(menus):
            continue
        demand = sum(not (m&~subset) for m in menus)
        if demand>room:
            return
        if demand==room:
            for i,m in enumerate(menus):
                if m&~subset:
                    keep[i] &= ~subset
    return [{t for i,t in enumerate(TYPES) if m>>i&1} for m in keep]


@lru_cache(None)
def products(inside,outside):
    """For two more palettes, project all nonempty cells of a three-set diagram."""
    def cells(n):
        for mask in range(1,16):
            if mask.bit_count()<=n:
                left = int(bool(mask&3))+2*int(bool(mask&12))
                right = int(bool(mask&5))+2*int(bool(mask&10))
                yield mask,left,right
    return tuple((a+4*c,b+4*d,u,v)
                 for u,a,b in cells(inside) for v,c,d in cells(outside))


def witnesses(anchor,left,right):
    """Return required pair cells overall and on each side of the reference."""
    either = inside = outside = 0
    for i,j in product(range(2),repeat=2):
        shared = left[i]&right[j]
        bit = 1<<(2*i+j)
        if shared:
            either |= bit
        if shared&anchor[0]:
            inside |= bit
        if shared&anchor[1]:
            outside |= bit
    return either,inside,outside


@lru_cache(2048)
def supported(a,b,either,inside,outside):
    return {(x,y) for x,y,u,v in products(a,b)
            if (u|v)&either==either and u&inside==inside and v&outside==outside}


def refine(menus,size,k,requirements):
    """Retain types having common pair support on all triples."""
    ids = {}
    units = []
    for i,menu in enumerate(menus):
        for t in sorted(menu):
            ids[i,t] = 1<<len(ids)
        units.append(sum(ids[i,t] for t in menu))
    live = sum(units)
    allowed = {bit:bit for bit in ids.values()}
    for (i,j),requirement in requirements.items():
        pairs = supported(min(size,4),min(k-size,4),*requirement)
        for x,y in pairs:
            if x in menus[i] and y in menus[j]:
                a,b = ids[i,x],ids[j,y]
                allowed[a] |= b
                allowed[b] |= a
    live,_ = partners.filter_pairs(live,units,allowed)
    if live:
        return [{t for t in menu if live&ids[i,t]} for i,menu in enumerate(menus)]


def allocations(n):
    """Presence of selected and unselected colors in one cell, and multiplicity."""
    if not n:
        return [(0,1)]
    return [(1,1),(2,1),(3,(1<<n)-2)]


@lru_cache(1024)
def joint_counts(sizes):
    """Count possible third sets by their relations to two fixed sets."""
    totals = Counter()
    for cells in product(*(allocations(n) for n in sizes)):
        (a,b,c,d) = [mask for mask,count in cells]
        first = (a|b)+4*(c|d)
        second = (a|c)+4*(b|d)
        if first in TYPES:
            totals[first,second] += prod(count for mask,count in cells)
    return totals


def two_references(anchor,rest,k,size,menus):
    """If a relation is forced, test the other distinct sets against it together."""
    for j,types in enumerate(menus):
        if len(types)!=1:
            continue
        t, = types
        demands = Counter((observed(anchor,c),observed(rest[j],c))
                          for i,c in enumerate(rest) if i!=j)
        for x,y in product(range(size+1),range(k-size+1)):
            sizes = (x,size-x,y,k-size-y)
            if sum(1<<i for i,n in enumerate(sizes) if n)!=t:
                continue
            counts = joint_counts(sizes)
            if all(sum(n for (a,b),n in counts.items() if a&u==u and b&v==v)>=need
                   for (u,v),need in demands.items()):
                break
        else:
            return False
    return True


def profiles(cuts,k,*,pairs=True,joint=True):
    """Necessary types by reference size. Unseen cells start unknown."""
    anchor,*rest = cuts
    wants = [observed(anchor,b) for b in rest]
    requirements = {(i,j):witnesses(anchor,rest[i],rest[j])
                    for i,j in combinations(range(len(rest)),2)}
    distinct = all(r&6 for r,_,_ in requirements.values())
    result = {}
    for size in range(1,k):
        if distinct:
            menus = hall(wants,k,size)
        else:
            menus = [{t for t in TYPES if t&w==w and capacity(t,k,size)} for w in wants]
        if not menus or not all(menus):
            continue
        if pairs and len(rest)<=32:
            menus = refine(menus,size,k,requirements)
        if menus and (not joint or not distinct or two_references(anchor,rest,k,size,menus)):
            result[size] = menus
    return result


def implications(profiles):
    """For each partner, return the masks of required and impossible cells."""
    if not profiles:
        raise ValueError('inconsistent palettes')
    for groups in zip(*profiles.values()):
        possible = set.union(*groups)
        present = absent = 15
        for t in possible:
            present &= t
            absent &= ~t
        yield present,absent


def anchored(graph,selected):
    """Recover cuts by matching across a block, allowing one missing endpoint."""
    for first,second in selected:
        m = max(len(first),len(second))
        if abs(len(first)-len(second))>1 or min(len(first),len(second))<2:
            continue
        side = set(first)|set(second)
        links = {x:graph[x]-side for x in side}
        if len(first)!=len(second):
            short = min((first,second),key=len)
            links[None] = set(range(len(graph)))-side-set().union(*(links[x] for x in short))
        left = list(first)+[None]*(m-len(first))
        right = list(second)+[None]*(m-len(second))
        adj = []
        for x in left:
            options = []
            for j,y in enumerate(right):
                a,b = links[x],links[y]
                if len(a)+len(b)>=m-1 and not a&b and all(b<=graph[z] for z in a):
                    options.append(j)
            adj.append(options)
        if not all(adj):
            continue
        try:
            matches = bands.matching(adj)
        except ArithmeticError:
            continue
        cuts = [(set(first),set(second))]
        for x,j in zip(left,matches):
            y = right[j]
            cuts.append(((links[x]|{y})-{None},(links[y]|{x})-{None}))
        yield cuts


def construct(graph,cuts,k,profiles):
    """Try monotonically decreasing incomparable partners in a topological order."""
    anchor,*rest = cuts
    weak = [i for i,p in enumerate(rest) if observed(anchor,p)&6!=6]
    if len(weak)>1:
        return
    if weak and observed(anchor,rest[weak[0]])&6==2:
        # Complement all sets and reverse the order together.
        return construct(graph,[(b,a) for a,b in cuts],k,{k-s for s in profiles})
    before = [set() for _ in rest]
    for i,j in combinations(range(len(rest)),2):
        relation = observed(rest[i],rest[j])
        if relation&2:
            before[j].add(i)
        if relation&4:
            before[i].add(j)
    order = []
    placed = set()
    while len(order)<len(rest):
        i = next((x for x in range(len(rest)) if x not in placed and before[x]<=placed),None)
        if i is None:
            return
        order.append(i)
        placed.add(i)
    full = (1<<k)-1
    for size in sorted(profiles,key=lambda s:abs(k-2*s)):
        center = (1<<size)-1
        masks = [center]+[0]*len(rest)
        # Rank the cross product directly, without listing the power set.
        for exceptional in ([],weak) if weak else ([],):
            rank = 0
            for i in order:
                if i in exceptional:
                    masks[i+1] = center|(1<<size)
                    continue
                q,r = divmod(rank,center)
                hi = (1<<(k-size))-1-q
                if hi<=0:
                    break
                masks[i+1] = (hi<<size)|(center-1-r)
                rank += 1
            if rank+len(exceptional)!=len(rest):
                continue
            live = [full]*len(graph)
            for (a,b),mask in zip(cuts,masks):
                for x in a:
                    live[x] &= mask
                for x in b:
                    live[x] &= full^mask
            if not all(live):
                continue
            answer = [(v&-v).bit_length()-1 for v in live]
            if all(answer[i]!=answer[j] for i,nb in enumerate(graph) for j in nb):
                return answer


def analyze(graph,k,raw):
    """Try matching first, then test overlapping sides even without an orientation."""
    for cuts in anchored(graph,raw):
        # A missing endpoint can leave a one-sided group. It is safe to
        # omit that group from the bounds, never to assume it is proper.
        required = [(a,b) for a,b in cuts if a and b]
        if len(required)<2:
            continue
        options = profiles(required,k)
        if not options:
            return None,required
        answer = construct(graph,cuts,k,options)
        if answer is not None:
            return answer,None
    if 3<=len(raw)<=33:
        sides = [(set(a),set(b)) for a,b in raw]
        for i,anchor in enumerate(sides):
            cuts = [anchor]+sides[:i]+sides[i+1:]
            if not profiles(cuts,k):
                return None,cuts
    return None,None
