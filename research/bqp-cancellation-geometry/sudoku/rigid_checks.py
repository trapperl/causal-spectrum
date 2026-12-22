"""Finite checks of the obstruction, kept separate from the strip solver."""
from collections import Counter,defaultdict
from itertools import combinations
from random import Random

from .rigid import graph,Board,scopes,WORDS
from .rigid_strip import strip
from .thirds import groups,propagate
from .sudoku import insert,bitlist
from .partners import filter_pairs


def structure(m):
    rows = [set(s) for s in scopes(m)]
    assert max(len(a&b) for a,b in combinations(rows,2))==1
    piv = {}
    for row in rows:
        insert(piv,sum(1<<j for j in row))
    assert len(piv)==m
    # Translation symmetry makes the first pinned row sufficient.
    free = set(range(m))-rows[0]
    seen = {min(free)}
    while True:
        new = seen | set().union(*(r&free for r in rows if r&seen))
        if seen==new:
            break
        seen = new
    assert seen==free
    print('size',m,'rank',len(piv),'connected free bits',len(seen))


def branches(m):
    """Directly check all local even words following each first-row pin."""
    scopes_m = scopes(m)
    group = [(2**16-1)<<(16*i) for i in range(m)]
    full = (1<<(16*m))-1
    support = {}
    for i,row in enumerate(scopes_m):
        for k,word in enumerate(WORDS):
            a = 1<<(16*i+k)
            s = full & ~group[i] | a
            for h,other in enumerate(scopes_m):
                if i==h:
                    continue
                for j in set(row)&set(other):
                    s &= ~sum(1<<(16*h+t) for t,w in enumerate(WORDS)
                              if w[other.index(j)]!=word[row.index(j)])
            support[a] = s
    def closed(mask):
        rel = {a:support[a]&mask for a in bitlist(mask)}
        got,edges = filter_pairs(mask,group,rel.copy())
        assert got==mask and edges==rel
    closed(full)
    for h,word in enumerate(WORDS):
        live = support[1<<h]
        closed(live)
        # Unknowns are the output bit for every observed (bit,input value).
        # Add one parity equation per supported input word, with no assumption
        # about slopes or invertibility of the unary maps.
        piv,ids = {},{}
        identity = 0
        for a in bitlist(live):
            i,k = divmod(a.bit_length()-1,16)
            eq = 0
            for j,v in zip(scopes_m[i],WORDS[k]):
                b = ids.setdefault((j,v),1<<len(ids))
                eq |= b
                if v:
                    identity |= b
            assert (identity&eq).bit_count()%2==0
            insert(piv,eq)
        assert identity and len(ids)==2*m-5 and len(piv)==len(ids)-1
    print('all 16 pins up to translation, bit images',len(ids),'rank',len(piv),
          'kernel consists of zero and identity')


def markers(g,m):
    """Recompute every local truth table from propagation on the actual strip."""
    palettes = {i:set(p) for i,p in enumerate(g.palette)}
    d,starts = groups(g.color,palettes,palettes)
    def literal(edge,color):
        i,j = edge
        return d.find(starts[edge]+sorted(palettes[i]&palettes[j]).index(color))
    bit_names = [literal(e,0) for e in g.source[:m]]
    leaders = [(i,j) for i,j in g.color if len(palettes[i]&palettes[j])==16]
    leaders = sorted((i,j) for i,j in leaders if i<j)
    assert len(leaders)==m
    full = (1<<16)-1
    predicates = {}
    sources = defaultdict(set)
    for i,(edge,row) in enumerate(zip(leaders,scopes(m),strict=True)):
        masks = defaultdict(int)
        keys = None
        for k,word in enumerate(WORDS):
            x = literal(edge,k+1)
            fixed = {abs(x):2 if x>0 else 1}
            propagate(d,fixed)
            for j,v in zip(row,word):
                s = bit_names[j]
                assert fixed[abs(s)]==(2 if (s>0)==bool(v) else 1)
            if keys is None:
                keys = set(fixed)
            # A pinned shared bit can fix additional events in a neighboring
            # row for some words only. Keep just total functions of this row.
            keys.intersection_update(fixed)
            for h,value in fixed.items():
                masks[h] |= (value==2)<<k
        masks = {x:masks[x] for x in keys}
        assert all(0<p<full for p in masks.values())
        single = {}
        for pos,j in enumerate(row):
            p = sum(w[pos]<<k for k,w in enumerate(WORDS))
            single[p] = ('bit',j,1)
            single[full^p] = ('bit',j,0)
        for x,p in masks.items():
            sources[x].add(i)
            for sign,bits in [(x,p),(-x,full^p)]:
                meaning = single.get(bits,('row',i,bits))
                assert predicates.setdefault(sign,meaning)==meaning
    for eq in d.long:
        assert set.intersection(*(sources[abs(d.find(v))] for v in eq))
    counts = Counter(predicates[d.find(x)] for x in range(1,len(d.link)))
    other = max(n for key,n in counts.items() if key[0]=='row')
    pairs = [(counts['bit',j,0],counts['bit',j,1]) for j in range(m)]
    assert all(min(p)>other for p in pairs)
    assert all(not set(p)&set(q) for p,q in combinations(pairs,2))
    assert all(a-b==10 and a==pairs[0][0]+12*j for j,(a,b) in enumerate(pairs))
    print('local tables verified for all',len(d.link)-1,'placement events')
    print('marker sizes first and last',pairs[0],pairs[-1],'largest unmarked class',other)


def solve_strip(m):
    g = graph(m)
    markers(g,m)
    board = Board(g)
    rows,cols = defaultdict(set),defaultdict(set)
    for i,j in board.holes:
        a = board.latin(i,j)
        rows[i].add(a)
        cols[j].add(a)
        assert board.cell(i,j*board.box)==0
    rng = Random(5019)
    def rename(keys):
        v = sorted(keys)
        return dict(zip(v,rng.sample(v,len(v))))
    rp,cp = rename(rows),rename(cols)
    ds = rename(set.union(*rows.values()))
    answers,stats = strip({(rp[i],cp[j]) for i,j in board.holes},
                          {rp[i]:{ds[a] for a in s} for i,s in rows.items()},
                          {cp[j]:{ds[a] for a in s} for j,s in cols.items()})
    assert len(answers)==len(board.holes)
    assert all(answers[rp[i],cp[j]]==ds[board.latin(i,j)] for i,j in board.holes)
    print('side',board.side,'recovered and verified',len(answers),'of',len(board.holes),stats)


def small():
    from .conditional import initial,solve
    from .map_checks import covers
    from .rigid_strip import reduce_events
    rng = Random(6033)
    live,units,al,cells,board = initial([0]*16)
    truth = [board(s) for s in covers(live,units,al)]
    assert len(set(truth))==288
    counts = Counter()
    for i in range(400):
        grid = [x if rng.random()<.3 else 0 for x in rng.choice(truth)]
        if i%2:
            grid[rng.randrange(16)] = rng.randint(1,4)
        valid = {t for t in truth if all(x in (0,y) for x,y in zip(grid,t))}
        live,units,al,cells,board = initial(grid)
        live,al,_ = reduce_events(live,units,al)
        assert {board(s) for s in covers(live,units,al)}==valid
        result = solve(grid,parity=True)
        counts[result['status']] += 1
        if result['status']=='sat':
            assert result['grid'] in valid
        elif result['status']=='unsat':
            assert not valid
    print('400 small grids, all sets preserved in parity prepass, combined',dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for m in (32,64,128,256):
        structure(m)
    branches(32)
    solve_strip(32)
    small()
