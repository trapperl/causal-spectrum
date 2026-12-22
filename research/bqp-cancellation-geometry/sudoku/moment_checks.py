"""Regression checks and certificate replay for the pair-count obstruction."""
from collections import Counter
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

from . import balance,moments
from .arithmetic import from_groups,propagate
from .balance_family import puzzle,system
from .capacity import scramble
from .conditional import initial,solve
from .map_checks import covers
from .thirds import groups

WORDS = tuple(w for w in product(range(2),repeat=7) if sum(w) in (0,4,5))
SECOND = tuple(w for w in product(range(2),repeat=7) if sum(w) in (0,3,4))


def local(words,a):
    for js in combinations(range(7),3):
        assert len({tuple(w[j] for j in js) for w in words})==8
    for pin in [None,0,1]:
        inputs = [w for w in words if pin is None or w[0]==pin]
        # Nonnegative witness in integer units, normalized by sum(mass).
        if pin is None:
            # Both supports have the same number of words at 3 and 4.
            # At 4 and 5 there are 35 and 21 choices, mixed in ratio 1 to 2.
            weights = {3:1,4:1} if a==3 else {4:3,5:10}
            mass = [weights.get(sum(w),0) for w in inputs]
        else:
            mass = [int(sum(w[1:])==a) for w in inputs]
        assert sum(mass)>0
        for j in range(int(pin is not None),7):
            assert 6*sum(m*w[j] for m,w in zip(mass,inputs))==a*sum(mass)
            assert any(not w[j] and w[:j]+(1,)+w[j+1:] in inputs for w in inputs)
        counts = Counter()
        for f in product(range(4),repeat=7):
            if pin is not None and f[0] in (1,2):
                continue
            counts['tested'] += 1
            if any(sum((code>>b)&1 for code,b in zip(f,w)) not in (0,a,a+1) for w in inputs):
                continue
            if all(all((code>>b)&1==b for code,b in zip(f,w)) for w in inputs):
                counts['identity'] += 1
            elif a==3 and pin==1 and f==(0,)+(1,)*6:
                counts['pinned flip'] += 1
            elif f.count(1)+f.count(2)==0:
                counts['constant'] += 1
            else:
                assert f.count(1)+f.count(2)==1 and f.count(3)==a
                counts['one varying'] += 1
        print('pin',pin,'legal inputs',len(inputs),'unit differences and marginals verified',dict(counts))
    possible = list(moments.totals(49,8,1,56,a,a+1))
    assert possible==([0] if a==4 else [0,21,24])
    print('weights',0,a,a+1,'plane totals remaining',possible)


def relabel(eqs,rng,n):
    names = [rng.choice((-1,1))*i for i in rng.sample(range(1,n+1),n)]
    rows = [tuple(names[x] for x in row) for row in eqs]
    rng.shuffle(rows)
    return rows,names


def raw(d,words):
    eqs,truth = system(d,words)
    rows,names = relabel(eqs,Random(221+d),len(truth))
    old,_,_ = balance.deductions(rows)
    assert not old
    fixed,links,proofs = moments.deductions(rows)
    assert len(fixed)==7**d and all(len(p)==56 for p in proofs)
    assert all(fixed[abs(x)]==int(x>0) for x in names[:7**d])
    if words==SECOND:
        assert len(proofs)==399 and d==3
        assert 147 in moments.totals(343,57,1,2793,3,4)
    propagate(rows,fixed)
    assert len(fixed)==len(truth)
    assert all(fixed[abs(x)]==int(t==(x>0)) for x,t in zip(names,truth))
    print('dimension',d,'menu',len(words),'tables',len(links),'old moves',len(old),'proofs',len(proofs),
          'point bits',7**d,'total Boolean values recovered',len(fixed))


def controls():
    # Enumerate every assignment of the seven points of the Fano plane.
    lines = {tuple(sorted((i,j,i^j))) for i,j in combinations(range(1,8),2)}
    assert len(lines)==7
    for a,b in combinations((1,2,3),2):
        legal = [w for w in product(range(2),repeat=7)
                 if all(sum(w[x-1] for x in line) in (0,a,b) for line in lines)]
        assert len(legal)>1
        assert {sum(w) for w in legal}<=set(moments.totals(7,3,1,7,a,b))
    # Exhaustively compare all uniform two-positive-weight menus on small
    # complete block designs, including pair multiplicities greater than one.
    checked = 0
    for n in range(4,10):
        for k in range(3,n):
            blocks = list(combinations(range(n),k))
            r = sum(0 in line for line in blocks)
            lam = sum(0 in line and 1 in line for line in blocks)
            hist = [(sum(w),{sum(w[j] for j in line) for line in blocks})
                    for w in product(range(2),repeat=n)]
            for a,b in combinations(range(1,k+1),2):
                possible = set(moments.totals(n,r,lam,len(blocks),a,b))
                assert all(s in possible for s,weights in hist if weights<={0,a,b})
                checked += 1
    print('Fano plane and',checked,'complete designs/menus, all true totals retained')


def grids():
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
        live,al,_ = balance.reduce_events(live,units,al,deduce=moments.deductions)
        assert {board(s) for s in covers(live,units,al)}==valid
        result = solve(grid,parity=True,balance=True,moments=True)
        counts[result['status']] += 1
        if result['status']=='sat':
            assert result['grid'] in valid
        if result['status']=='unsat':
            assert not valid
    print('400 small boards, all solution sets preserved, combined',dict(counts))


def replay(write=False):
    board = puzzle(2,WORDS)
    print('side',board.side,'holes',len(board.holes))
    args,truth = scramble(board,7103)
    del board
    signs,_ = groups(*args)
    eqs = [tuple(signs.find(x) for x in row) for row in signs.long]
    unique = sorted(set(tuple(sorted(g)) for g in eqs))
    periods = Counter(g for c,g in from_groups(unique).values())
    assert set(periods)=={1}
    old,views,_ = balance.deductions(eqs)
    assert not old and len(views)==56
    print('placement variables',len(signs.link)-1,'integer periods',dict(periods),
          'tables',len(views),'old moves',len(old))
    rows = balance.canonical(eqs)
    del signs,eqs,unique
    answer,links,proofs = balance.strip(*args,deduce=moments.deductions)
    assert answer==truth and len(proofs)==1
    path = Path(__file__).with_name('moment_proof.json')
    if write:
        path.write_text(json.dumps(dict(links=links,proof=proofs[0]),separators=(',',':'))+'\n')
    saved = json.loads(path.read_text())
    indexed = {int(i):v for i,v in saved['links'].items()}
    proof = saved['proof']
    terms,divisor = moments.verify(rows,indexed,proof)
    assert len(terms)==49 and divisor==0
    assert not moments.verify(rows,indexed,proof[:-1])
    assert not moments.verify(rows,indexed,proof+[proof[0]])
    assert not moments.verify(rows,{**indexed,proof[0]:indexed[proof[0]][1:]},proof)
    print('verified proof with',len(proof),'tables, excluded',len(terms),
          'recovered',len(answer),'of',len(truth),'digits, rejected three corruptions')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    local(WORDS,4)
    local(SECOND,3)
    controls()
    raw(2,WORDS)
    raw(3,WORDS)
    raw(3,SECOND)
    grids()
    replay('--write' in sys.argv)
