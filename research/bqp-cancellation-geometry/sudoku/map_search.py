"""Turn an exact-one problem into constraints on its own transformations."""
from collections import Counter, defaultdict
from .alphabets import events, normalize, valid
from .partners import filter_pairs
from .sudoku import bitlist


def weights(live,units):
    out = Counter()
    for g in units:
        out.update(bitlist(g & live))
    return dict(out)


def graph(live,units,allowed):
    """Keep only incompatibility and each event’s number of requirements."""
    vertices = tuple(bitlist(live))
    edges = {x:set(bitlist(live & ~allowed[x])) for x in vertices}
    colors = weights(live,units)
    return edges,colors


def refine(edges,other,left,right):
    """Simultaneous refinement. A mismatch rules out the prescribed images."""
    if Counter(left.values())!=Counter(right.values()):
        return None
    while True:
        ids = {}
        def split(edges,labels):
            out = {}
            for x,neighbors in edges.items():
                signature = labels[x],tuple(sorted(labels[y] for y in neighbors))
                out[x] = ids.setdefault(signature,len(ids))
            return out
        a,b = split(edges,left),split(other,right)
        if Counter(a.values())!=Counter(b.values()):
            return None
        if len(ids)==len(set(left.values())):
            return a,b
        left,right = a,b


def classes(colors):
    groups = defaultdict(list)
    for x,k in colors.items():
        groups[k].append(x)
    return groups


def pair_images(edges,other,left,right,limit,stats):
    """Reuse pair support on ambiguous images. Each image is an exact-one choice."""
    source,target = classes(left),classes(right)
    active = [k for k,xs in source.items() if len(xs)>1]
    if not active or sum(len(source[k])**2 for k in active)>limit:
        return None
    buckets = defaultdict(int)
    ids = {}
    for k in active:
        for x in source[k]:
            for y in target[k]:
                bit = 1<<len(ids)
                ids[bit] = x,y
                buckets[0,x] |= bit
                buckets[1,y] |= bit
    allowed = {}
    for a,(x,y) in ids.items():
        allowed[a] = a | sum(b for b,(u,v) in ids.items()
                            if u!=x and v!=y and (u in edges[x])==(v in other[y]))
    live,_ = filter_pairs((1<<len(ids))-1,list(buckets.values()),allowed)
    stats['map_filters'] += 1
    stats['map_candidates_cut'] += len(ids)-live.bit_count()
    menus = defaultdict(list)
    for a in bitlist(live):
        x,y = ids[a]
        menus[x].append(y)
    return menus


def verify(live,units,allowed,mapping,a,b):
    """Check the permutation, prescribed move, coverage weights and compatibility."""
    names = set(bitlist(live))
    if set(mapping)!=names or set(mapping.values())!=names:
        return False
    if a==b or mapping.get(a)!=b or not any(a & g and b & g for g in units):
        return False
    def image(mask):
        return sum(mapping[x] for x in bitlist(mask & live))
    degree = weights(live,units)
    return (all(degree[x]==degree[y] for x,y in mapping.items())
            and all(image(allowed[x])==allowed[mapping[x]] & live for x in names))


def force(left,right,x,y):
    k = max(left.values())+1
    return {**left,x:k},{**right,y:k}


def matching_links(edges,groups):
    """Recognize uniform relations and matchings, possibly complemented."""
    links = {x:{} for x in edges}
    signature = {}
    for i,xs in groups.items():
        x = xs[0]
        for j,ys in groups.items():
            count = len(ys)-int(i==j)
            d = sum(y in edges[x] for y in ys)
            signature[i,j] = d
            if d in (0,count):
                continue
            if len(xs)!=len(ys) or min(d,count-d)!=1:
                return None
            for u in xs:
                links[u][j] = next(v for v in ys if v!=u and (v in edges[u])==(d==1))
    return links,signature


def transport(source,target_links,target,left,stats):
    """Given one image, force the entire connected component of matching links."""
    used = set()
    out = {}
    for a in left:
        if a in out:
            continue
        for b in target[left[a]]:
            if b in used:
                continue
            stats['root_tests'] += 1
            proposal = {}
            taken = set()
            todo = [(a,b)]
            while todo:
                x,y = todo.pop()
                if x in proposal:
                    if proposal[x]!=y:
                        break
                    continue
                if y in taken:
                    break
                proposal[x] = y
                taken.add(y)
                for key,u in source[x].items():
                    todo.append((u,target_links[y][key]))
            else:
                out.update(proposal)
                used.update(taken)
                break
        else:
            return None
    return out


def propose(edges,other,left,right,stats,limit,links=True):
    """Exact on matching links. Greedy continuation elsewhere can miss maps."""
    while True:
        pair = refine(edges,other,left,right)
        if pair is None:
            return None
        left,right = pair
        source,target = classes(left),classes(right)
        # First try matching common names to themselves, then in stable order.
        guess = {}
        for k,xs in source.items():
            ys = target[k]
            if len(xs)==1:
                guess[xs[0]] = ys[0]
                continue
            same = set(xs).intersection(ys)
            guess.update((x,x) for x in same)
            guess.update(zip((x for x in xs if x not in same),
                             (y for y in ys if y not in same),strict=True))
        if all({guess[u] for u in neighbors}==other[guess[x]]
               for x,neighbors in edges.items()):
            return guess
        if links:
            first = matching_links(edges,source)
            if first is not None:
                second = matching_links(other,target)
                stats['exact_calls'] += 1
                if second is None or first[1]!=second[1]:
                    return None
                return transport(first[0],second[0],target,left,stats)
        menus = pair_images(edges,other,left,right,limit,stats)
        if menus is not None and not menus:
            return None
        def choices(x):
            return target[left[x]] if menus is None else menus[x]
        x = min((x for x in left if len(source[left[x]])>1),
                key=lambda x:(len(choices(x)),x in choices(x),x))
        ys = choices(x)
        if not ys:
            return None
        y = x if x in ys else ys[0]
        stats['ties' if len(ys)>1 else 'forced_images'] += 1
        left,right = force(left,right,x,y)


def step(live,units,allowed,stats,limit=96,strict=False,links=True):
    edges,colors = graph(live,units,allowed)
    if strict:
        for i,g in enumerate(sorted({live & g for g in units}),1):
            edges[-i] = set(bitlist(g))
            colors[-i] = 0
            for x in edges[-i]:
                edges[x].add(-i)
    base,_ = refine(edges,edges,colors,colors)
    seen = set()
    for group in sorted({g & live for g in units},key=lambda g:(g.bit_count(),g)):
        buckets = defaultdict(list)
        for x in bitlist(group):
            buckets[base[x]].append(x)
        for options in buckets.values():
            for i,b in enumerate(options):
                certificates = []
                for a in options[i+1:]:
                    if (a,b) in seen:
                        continue
                    seen.add((a,b))
                    stats['seeds'] += 1
                    f = propose(edges,edges,*force(base,base,a,b),stats,limit,links)
                    if f is not None:
                        f = {x:y for x,y in f.items() if x>0}
                        if not verify(live,units,allowed,f,a,b):
                            raise ArithmeticError('failed map verification')
                        certificates.append((a,b,f))
                if certificates:
                    return certificates
    return []


def solve(sizes,tables,*,limit=96,audit=None,strict=False,links=True):
    """No search over assignments. A batch shares a target in one exact-one group."""
    if type(limit)!=int or limit<0:
        raise ValueError('nonnegative image budget required')
    sizes,tables = normalize(sizes,tables)
    live,units,allowed,decode,_,_ = events(sizes,tables)
    stats = Counter()
    while True:
        if not all(live & g for g in units):
            return 'unsat',None,dict(stats)
        live,allowed = filter_pairs(live,units,{x:allowed[x] & live for x in bitlist(live)})
        if not live and units:
            return 'unsat',None,dict(stats)
        if all((live & g).bit_count()==1 for g in units):
            x = decode(live)
            if not valid(sizes,tables,x):
                raise ArithmeticError('invalid witness')
            return 'sat',x,dict(stats)
        certs = step(live,units,allowed,stats,limit,strict,links)
        if not certs:
            return 'unknown',None,dict(stats)
        # Every removed source is mutually exclusive with every other one.
        moves = {a for a,b,f in certs}
        target = certs[0][1]
        if (target in moves or len(moves)!=len(certs) or any(b!=target for a,b,f in certs)
                or not any(g & target and g & sum(moves)==sum(moves) for g in units)):
            raise ArithmeticError('invalid deletion batch')
        if audit:
            audit(live,units,allowed,certs)
        stats['rounds'] += 1
        stats['maps'] += len(certs)
        stats['noninvolutions'] += sum(any(f[y]!=x for x,y in f.items()) for a,b,f in certs)
        group_set = {g & live for g in units}
        stats['breaks_groups'] += sum(any(sum(f[x] for x in bitlist(live & g)) not in group_set
                                      for g in units) for a,b,f in certs)
        live &= ~sum(a for a,b,f in certs)
