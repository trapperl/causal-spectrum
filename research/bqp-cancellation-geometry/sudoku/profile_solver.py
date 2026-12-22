"""Compile local perfect matchings to exact XOR lists, retaining witness tags."""
from collections import Counter,defaultdict
from dataclasses import replace
from itertools import combinations_with_replacement
from math import comb,isqrt

from . import bands,orbit_coordinates as oc,trellis


def matchings(left,right,edges,limit,clones=False):
    """Enumerate with polynomial delay. None is a menu overflow, [] a shortage."""
    if len(left)!=len(right):
        return []
    order = sorted(left,key=lambda x:(len(edges[x]),x))
    todo = [((),frozenset(right))]
    answers = []
    while todo:
        chosen,free = todo.pop()
        if not free:
            answers.append(chosen)
            if len(answers)>limit:
                return None
            continue
        index = {x:i for i,x in enumerate(sorted(free))}
        suffix = order[len(chosen):]
        # Identical copies of a demand are consecutive. Require increasing
        # images so that a permutation of copies never duplicates a profile.
        def legal(x):
            values = edges[x]&free
            if clones and chosen and x[0]==chosen[-1][0][0]:
                values = {y for y in values if y>chosen[-1][1]}
            return values
        adj = [[index[y] for y in legal(x)] for x in suffix]
        try:
            bands.matching(adj)
        except ArithmeticError:
            continue
        x = suffix[0]
        for y in sorted(legal(x),reverse=True):
            todo.append((chosen+((x,y),),free-{y}))
    return answers


def blocks(left,right,edges,limit,clones=False):
    """Keep exactly the edges belonging to some local perfect matching."""
    L,R = sorted(left),sorted(right)
    index = {y:j for j,y in enumerate(R)}
    if len(L)!=len(R):
        yield []
        return
    try:
        base = bands.matching([[index[y] for y in sorted(edges[x])] for x in L])
    except ArithmeticError:
        yield []
        return
    # Contract the base matching. Every other permitted matching differs
    # along directed cycles, which stay in strongly connected components.
    owner = {R[j]:x for x,j in zip(L,base)}
    out = {x:{owner[y] for y in edges[x]} for x in L}
    back = {x:set() for x in L}
    for x in L:
        for y in out[x]:
            back[y].add(x)
    def reach(x,graph):
        todo = [x]
        seen = {x}
        for v in todo:
            for u in graph[v]:
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
        return seen
    remaining = set(L)
    for x in L:
        if x in remaining:
            part = reach(x,out)&reach(x,back)
            remaining -= part
            mates = {y for y in R if owner[y] in part}
            yield matchings(part,mates,edges,limit,clones)


def select(rows,target,limit):
    """Each menu consists of masks. Tags record the chosen option per component."""
    bits = max(1,(max(map(len,rows),default=1)-1).bit_length())
    tagged = ([(v,j<<(bits*i)) for j,v in enumerate(row)] for i,row in enumerate(rows))
    reduced = trellis.reduce_options(target,tagged)
    return trellis.count_options(max(1,isqrt(len(rows))),reduced,bits,len(rows),limit)


def stats(report):
    return dict(binary=report.binary,free=report.free,width=report.width,peak=report.peak,
                states=report.states,merges=report.merges)


def local(g,axis,menu_limit,state_limit):
    """Choose matchings through one axis. The remaining pair demands are XOR bits."""
    a,b = (i for i in range(3) if i!=axis)
    # A repeated demand is allowed on one pair of axes. Choose that pair
    # as (axis,a), leaving unit totals on both relations incident to b.
    repeated = {frozenset((x[0],y[0])) for x in g for y,w in g[x].items() if w>1}
    if len(repeated)>1 or (repeated and axis not in next(iter(repeated))):
        return
    if frozenset((axis,b)) in repeated:
        a,b = b,a
    pairs = [(y,z) for y in sorted(g) if y[0]==a for z in sorted(g[y]) if z[0]==b]
    index = {pair:i for i,pair in enumerate(pairs)}
    witness = []
    rows = []
    for x in sorted(g):
        if x[0]!=axis:
            continue
        left = {(y,i) for y,w in g[x].items() if y[0]==a for i in range(w)}
        right = {(z,0) for z in g[x] if z[0]==b}
        edges = {u:{(z,0) for z in g[u[0]] if (z,0) in right} for u in left}
        for options in blocks(left,right,edges,menu_limit,clones=True):
            if options is None:
                return
            if not options:
                return None,dict(rule='profiles',axis=axis,reason='local shortage')
            options = [tuple((v,w) for (v,_),(w,_) in opt) for opt in options]
            witness.append((x,options))
            rows.append([sum(1<<index[pair] for pair in matching) for matching in options])
    report = select(rows,(1<<len(pairs))-1,state_limit)
    if report.count is None:
        return
    info = dict(rule='profiles',axis=axis,blocks=len(rows),largest=max(map(len,rows)),
                **stats(report))
    if not report.count:
        return None,info
    table = Counter()
    for j,(x,options) in zip(report.solutions[0],witness,strict=True):
        for y,z in options[j]:
            table[tuple(sorted((x,y,z)))] += 1
    return table,info


def schedules(needs,r,limit):
    """A profile specifies e=z-x for every d=y-x at one starting position x."""
    A,B,C = [sorted(k for i,j,k in needs if (i,j)==pair) for pair in ((0,1),(0,2),(1,2))]
    edges = {d:{e for e in B if (e-d)%r in C} for d in A}
    raw = matchings(A,B,edges,limit)
    if not raw:
        return
    profiles = sorted(tuple(dict(row)[d] for d in A) for row in raw)
    if comb(len(profiles)+r-1,r)>limit:
        return
    gaps = [tuple((e-d)%r for d,e in zip(A,row)) for row in profiles]
    hist = [Counter(row) for row in gaps]
    # Only counts enter this filter. No order of starting positions is chosen.
    menus = set()
    surviving = 0
    for choose in combinations_with_replacement(range(len(profiles)),r):
        if all(sum(hist[j][c] for j in choose)==r for c in C):
            menus.add(tuple(sorted(set(choose))))
            surviving += 1
    return A,C,profiles,gaps,sorted(menus,key=lambda s:(len(s),s)),surviving


def replay(g,proof):
    """Independently check the relative assignments and all pair margins."""
    chart = [[tuple(x) for x in row] for row in proof['axes']]
    r = len(chart[0])
    needs = oc.quotient(g,chart,r)
    if not needs:
        raise ValueError('missing rotation')
    A = sorted(k for i,j,k in needs if (i,j)==(0,1))
    code,words = proof['code'],proof['words']
    if (len(code)!=r or any(type(j)!=int or not 0<=j<len(words) for j in code)
            or set(code)!=set(range(len(words))) or any(len(row)!=len(A) or
            any(type(v)!=int or not 0<=v<r for v in row) for row in words)
            or len(set(map(tuple,words)))!=len(words)):
        raise ValueError('invalid profile code')
    X,Y,Z = chart
    table = Counter()
    for x,j in enumerate(code):
        for d,e in zip(A,words[j]):
            table[X[x],Y[(x+d)%r],Z[(x+e)%r]] += 1
    from .margin_folding import margins
    if margins(table)!=g:
        raise ValueError('incorrect profile assignment')
    return table


def minimum(g,chart,limit=4096,state_limit=4096):
    """Minimize the number of distinct profiles in this chart if budgets suffice."""
    r = len(chart[0])
    needs = oc.quotient(g,chart,r)
    if not needs or any(len(row)!=r for row in chart):
        return
    data = schedules(needs,r,limit)
    if not data:
        return
    A,C,profiles,gaps,menus,surviving = data
    info = dict(rule='partial rotation',profiles=len(profiles),period=r,
                histograms=len(set(tuple(sorted(row)) for row in gaps)),
                multisets=comb(r+len(profiles)-1,r),surviving=surviving,
                lower=len(menus[0]) if menus else None)
    # Each physical (y,z) is represented by (y,z-y). Every assignment hits
    # exactly r*len(C) pairs, hence odd coverage everywhere means coverage one.
    ids = {c:i for i,c in enumerate(C)}
    masks = [[sum(1<<(((x+d)%r)*len(C)+ids[c]) for d,c in zip(A,row))
              for row in gaps] for x in range(r)]
    for attempt,menu in enumerate(menus,1):
        rows = [[row[j] for j in menu] for row in masks]
        report = select(rows,(1<<(r*len(C)))-1,state_limit)
        if report.count is None:
            return
        if report.count:
            proof = dict(axes=chart,code=report.solutions[0],words=[profiles[j] for j in menu])
            info.update(minimum=len(menu),attempts=attempt,proof=proof,**stats(report))
            return replay(g,proof),info
    return None,info


def discover(g,*,menu_limit=64,state_limit=4096):
    """Assume balanced margins. Budget exits never refute the input."""
    if not g:
        return
    for source,chart,r in oc.frames(g):
        if len(chart[0])==r:
            hit = minimum(g,chart,state_limit=state_limit)
            if hit is not None:
                return hit
    for axis in range(3):
        hit = local(g,axis,menu_limit,state_limit)
        if hit is not None:
            return hit


def count_live(n,live,*,menu_limit=64,state_limit=4096):
    """Try four pairs of unit families on a full Sudoku exact-cover mask.

    The returned report counts every completion of this mask. An overflow
    skips the chosen projection and never contributes an impossibility proof.
    """
    from .sudoku import structure,bitlist
    units,_ = structure(n)
    size = n*n
    ids = defaultdict(list)
    for i,unit in enumerate(units):
        for x in bitlist(unit&live):
            ids[x].append(i)
    for a,b in ((0,1),(0,2),(0,3),(1,2)):
        left = set(range(a*size,(a+1)*size))
        right = set(range(b*size,(b+1)*size))
        edges = {x:set() for x in left}
        placements = {}
        for bit,keys in ids.items():
            u,v = keys[a],keys[b]
            edges[u].add(v)
            placements[u,v] = bit
        target = sum(1<<i for i in range(len(units)) if i//size not in (a,b))
        lists,words = [],[]
        for opts in blocks(left,right,edges,menu_limit):
            if opts is None:
                break
            masks,assignments = [],[]
            for matching in opts:
                cells = sum(placements[p] for p in matching)
                mask = 0
                for bit in bitlist(cells):
                    for i in ids[bit]:
                        if i//size not in (a,b):
                            mask |= 1<<i
                if mask.bit_count()==2*len(matching):
                    masks.append(mask)
                    assignments.append(cells)
            lists.append(masks)
            words.append(assignments)
            if not masks:
                return trellis.Report(0,(),0,0,0,0,0,0,0)
        else:
            report = select(lists,target,state_limit)
            if report.count is None:
                continue
            def unpack(choices):
                cells = sum(row[j] for row,j in zip(words,choices,strict=True))
                if any((cells&group).bit_count()!=1 for group in units):
                    raise ArithmeticError('profile lift failed')
                return tuple((bit.bit_length()-1)%n+1 for bit in bitlist(cells))
            return replace(report,solutions=tuple(map(unpack,report.solutions)))
