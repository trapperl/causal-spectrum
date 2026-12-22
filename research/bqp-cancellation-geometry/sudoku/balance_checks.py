"""Finite checks for the all-modulus obstruction and the counting certificates."""
from collections import Counter
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

from .arithmetic import from_groups
from .balance import canonical,deductions,reduce_events,strip,verify
from .balance_family import HIGH,LOW,blocks,puzzle,system
from .capacity import scramble
from .conditional import initial,solve
from .map_checks import covers
from .rigid_strip import projection
from .thirds import groups


def local():
    for name,words in [('high',HIGH),('low',LOW)]:
        for js in combinations(range(7),3):
            assert len({tuple(w[j] for j in js) for w in words})==8
        for pin in [None,0,1]:
            subset = [w for w in words if pin is None or w[0]==pin]
            # Each unpinned unit vector is a difference of two permitted words.
            for i in range(int(pin is not None),7):
                assert any(not w[i] and w[:i]+(1,)+w[i+1:] in subset for w in subset)
        print(name,len(words),'triple projections and integer differences verified')
    # Unary output functions are 0, identity, flip or 1. Up to relabeling the
    # pinned coordinate, only the three input menus below need to be checked.
    for pin in [None,0,1]:
        inputs = [w for w in HIGH if pin is None or w[0]==pin]
        tested = Counter()
        for f in product(range(4),repeat=7):
            if pin is not None and f[0] in (1,2):
                continue
            tested['tried'] += 1
            images = {tuple((a>>v)&1 for a,v in zip(f,w)) for w in inputs}
            if not images.issubset(HIGH):
                continue
            if all(all((a>>v)&1==v for a,v in zip(f,w)) for w in inputs):
                tested['identity'] += 1
            elif all(a==0 for a in f):
                tested['zero'] += 1
            else:
                assert f.count(3)>=5
                tested['five_or_more_fixed_ones'] += 1
        print('high pin',pin,dict(tested))


def geometry(d):
    n = 7**d
    lines = list(blocks(d))
    pairs = Counter(p for line,_ in lines for p in combinations(sorted(line),2))
    assert len(pairs)==n*(n-1)//2 and set(pairs.values())=={1}
    columns = [set(line) for line,w in lines if w==LOW]
    assert len(columns)==n//7 and len(set.union(*columns))==n
    assert all(len(line&set(scope))<=1 for line in columns for scope,w in lines if w==HIGH)
    fixed,links,proofs = deductions([tuple(x+1 for x in g) for g in system(d)[0]])
    assert len(proofs)==n and len(links)==len(lines)
    assert fixed==dict.fromkeys(range(1,n+1),1)
    print('dimension',d,'lines',len(lines),'raw groups',len(links),
          'certificates',len(proofs),'bounds',sorted({(p[-2],p[-1]) for p in proofs}))


def controls():
    # Two unrelated exact-one selectors over the same signed terms. The
    # second table either allows the five-one pattern or rules it out.
    rng = Random(8704)
    for case in range(40):
        low = LOW+(HIGH[1],) if case%2 else LOW
        rows = []
        k = 7
        choices = []
        for words in (HIGH,low):
            group = tuple(range(k+1,k+1+len(words)))
            k += len(words)
            rows.append(group)
            choices.append(group)
            for j in range(7):
                rows.append((-(j+1),)+tuple(a for a,w in zip(group,words) if w[j]))
        names = [0]+[i*rng.choice((-1,1)) for i in rng.sample(range(1,k+1),k)]
        rows = [tuple(names[abs(q)]*(1 if q>0 else -1) for q in row) for row in rows]
        rng.shuffle(rows)
        fixed,links,proofs = deductions(rows)
        truth = set(HIGH)&set(low)
        assert len(truth)==1+case%2
        for w in truth:
            ones = {j+1 for j,b in enumerate(w) if b}
            ones.update((choices[0][HIGH.index(w)],choices[1][low.index(w)]))
            answer = {abs(names[i]):int((i in ones)==(names[i]>0)) for i in range(1,k+1)}
            assert all(sum(answer[abs(x)]==int(x>0) for x in row)==1 for row in rows)
            assert all(answer[x]==v for x,v in fixed.items())
        if case%2==0:
            assert len(proofs)==7
    print('40 relabeled signed controls, all genuine solutions retained')


def replay(write=False):
    b = puzzle(2)
    print('side',b.side,'holes',len(b.holes))
    args,truth = scramble(b,208)
    del b
    signs,_ = groups(*args)
    eqs = [tuple(signs.find(x) for x in row) for row in signs.long]
    unique = sorted(set(tuple(sorted(g)) for g in eqs))
    fixed,rank = projection(unique)
    periods = Counter(g for c,g in from_groups(unique).values())
    print('placement variables',len(signs.link)-1,'distinct long equations',len(unique),
          'binary rank',rank,'forced',len(fixed),'integer periods',dict(periods))
    assert not fixed and set(periods)=={1}
    rows = canonical(eqs)
    del signs,eqs,unique
    answer,links,proofs = strip(*args)
    assert answer==truth
    assert len(links)==56 and len(proofs)==49
    assert all(p[-2:]==(29,19) for p in proofs)
    path = Path(__file__).with_name('balance_proofs.json')
    if write:
        path.write_text(json.dumps(dict(links=links,proofs=proofs),separators=(',',':'))+'\n')
    saved = json.loads(path.read_text())
    indexed = {int(i):v for i,v in saved['links'].items()}
    assert len(saved['proofs'])==len(proofs)
    assert len({p[0] for p in saved['proofs']})==len(proofs)
    assert all(verify(rows,indexed,p) for p in saved['proofs'])
    assert {p[0] for p in saved['proofs']}=={p[0] for p in proofs}
    x,l,u,lo,hi = proofs[0]
    assert not verify(rows,indexed,(x,l,u,lo,hi-1))
    assert not verify(rows,indexed,(x,l+l,u,2*lo-1,hi))
    print('verified',len(saved['proofs']),'bounds',lo,hi,'recovered',len(answer),'of',len(truth))


def small():
    rng = Random(441193)
    live,units,al,cells,board = initial([0]*16)
    truth = [board(s) for s in covers(live,units,al)]
    assert len(truth)==288
    counts = Counter()
    for i in range(400):
        grid = [x if rng.random()<.3 else 0 for x in rng.choice(truth)]
        if i%2:
            grid[rng.randrange(16)] = rng.randint(1,4)
        valid = {t for t in truth if all(x in (0,y) for x,y in zip(grid,t))}
        live,units,al,cells,board = initial(grid)
        live,al,_ = reduce_events(live,units,al)
        assert {board(s) for s in covers(live,units,al)}==valid
        result = solve(grid,parity=True,balance=True)
        counts[result['status']] += 1
        if result['status']=='sat':
            assert result['grid'] in valid
        if result['status']=='unsat':
            assert not valid
    print('400 small boards, all solution sets preserved, combined',dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    local()
    geometry(2)
    geometry(3)
    controls()
    small()
    replay('--write' in sys.argv)
