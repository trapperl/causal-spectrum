"""Check the finite classification, chain propagation and scrambled grid lifts."""
from collections import Counter,defaultdict
from itertools import combinations,combinations_with_replacement,product
from random import Random

from . import balance,census,moments
from .arithmetic import propagate
from .capacity import scramble
from .census_family import planes,puzzle,system
from .conditional import initial,solve
from .map_checks import covers
from .moment_checks import relabel


def classify():
    # Independent finite proof. Enumerate sorted column totals, never bit grids.
    pairs = [(i,j) for i in range(8) for j in range(8-i)]
    weak,strong = [],[]
    checked = 0
    for ts in combinations_with_replacement(range(8),7):
        checked += 1
        s = sum(ts)
        # Each ordered true pair from distinct columns occurs once.
        B,r = divmod(s*s-sum(t*t for t in ts)-21*s,5)
        if r or B<0:
            continue
        modes = [(i,j) for i,j in pairs if 4*i+5*j==s]
        directions = [d for d in combinations_with_replacement(modes,7)
                      if sum(j for i,j in d)==B]
        if not directions:
            continue
        pure = min(d.count((7,0)) for d in directions)
        for dest,bound in ((weak,0),(strong,pure)):
            for t in set(ts):
                on = s-t-21
                if t and not 0<=on<=7-bound:
                    break
                off = [j for i,j in pairs if i>=bound and 4*i+5*j==s-t]
                if not any(sum(p)+t*on==B for p in combinations_with_replacement(off,7-t)):
                    break
            else:
                dest.append(ts)
    expected = [(0,)*7,(0,0,6,6,6,6,6)]+[(0,0,t,7,7,7,7) for t in range(8)]
    assert checked==3432 and sorted(expected)==strong
    assert set(weak)-set(strong)=={(3,3,4,4,4,5,5)}
    print('checked',checked,'sorted profiles, before direction bound',len(weak),
          'after',len(strong),'removed',set(weak)-set(strong))
    return strong


def witnesses():
    # Build every predicted 49-bit solution. Test the original lines directly.
    col = [127<<(7*j) for j in range(7)]
    lines = [sum(1<<x for x in line) for line in planes([7])]
    allbits = {0}
    for full in combinations(range(7),4):
        base = sum(col[j] for j in full)
        for j in set(range(7))-set(full):
            allbits.update(base | (v<<(7*j)) for v in range(128))
    for full in combinations(range(7),5):
        base = sum(col[j] for j in full)
        allbits.update(base & ~l for l in lines)
    assert len(allbits)==14316
    assert all((w&line).bit_count() in (0,4,5) for w in allbits for line in lines)
    hist = Counter(tuple((w&c).bit_count() for c in col) for w in allbits)
    assert {tuple(sorted(t)) for t in hist}==set(classify())
    sizes = []
    for h in range(8):
        valid = [t for t in hist if all(k in (0,4,5) for k in t[h:])]
        sizes.append(sum(hist[t] for t in valid))
        expected = tuple(frozenset(v) for v in zip(*valid))
        assert census.support(7,4,5,[range(8)]*h+[{0,4,5}]*(7-h))==expected
    assert sizes==[1,1,1,1,170,1246,4936,14316]
    print('witness counts by missing lines',sizes)
    # Recheck count projections on arbitrary local restrictions.
    rng = Random(551)
    for i in range(200):
        allowed = [{t for t in range(8) if rng.random()<.63} for _ in range(7)]
        valid = [t for t in hist if all(x in domain for x,domain in zip(t,allowed))]
        expected = tuple(frozenset(t[j] for t in valid) for j in range(7))
        assert census.support(7,4,5,allowed)==expected
    print('200 restricted projections match the full witness list')


def controls():
    # Exhaust point sets at order three and whole-column sets at order five.
    count = menus = 0
    for q in (3,5):
        lines = [[q*j+(m*j+b)%q for j in range(q)] for m in range(q) for b in range(q)]
        for a,b in combinations(range(1,q+1),2):
            menus += 1
            out = census.support(q,a,b,[range(q+1)]*q)
            data = product(range(2),repeat=9) if q==3 else product(range(2),repeat=5)
            for sample in data:
                v = sample if q==3 else tuple(x for x in sample for _ in range(5))
                if all(sum(v[x] for x in l) in (0,a,b) for l in lines):
                    count += 1
                    assert all(sum(v[q*j:q*j+q]) in out[j] for j in range(q))
    print('order-three and order-five controls retained',count,'solutions across',menus,'menus')


def chain(holes):
    eqs,truth = system(holes)
    rows,names = relabel(eqs,Random(503+len(holes)),len(truth))
    assert not balance.deductions(rows)[0] and not moments.deductions(rows)[0]
    fixed,links,proofs = census.deductions(rows)
    assert len(proofs)==len(holes)
    domains,rounds = census.analyze(balance.canonical(rows),links,proofs)
    assert len(domains)==6*len(holes)+1
    unique = holes[0]<=3
    assert len(fixed)==(7*len(domains) if unique else 0)
    if unique:
        assert rounds==len(holes)
    print('chain',len(holes),'first omissions',holes[0],'previous moves 0, fixed points',
          len(fixed),'rounds',rounds,end=' ')
    propagate(rows,fixed)
    answer,_,_ = census.construct(rows)
    assert len(answer)==len(truth)
    assert all(sum(answer[abs(x)]==int(x>0) for x in g)==1 for g in rows)
    original = {abs(x):int(t==(x>0)) for x,t in zip(names,truth)}
    assert (answer==original)==unique
    if unique:
        assert fixed==answer
    print('verified Boolean values',len(answer))


def cycles():
    # A weight-one column, three full columns and one empty leave two ports
    # that must have opposite totals. A triangle is locally stable but impossible.
    domains = {i:{0,7} for i in range(3)}
    factors = []
    for j in range(3):
        aux = [(j,k) for k in range(5)]
        domains.update({g:{v} for g,v in zip(aux,[1,7,7,7,0])})
        factors.append((7,4,5,[j,(j+1)%3]+aux))
    assert census.close(factors,domains)==(domains,0)
    assert not any(all(t[j]+t[(j+1)%3]==7 for j in range(3))
                   for t in product((0,7),repeat=3))
    # With three ports and no fixed empty, the relation is exactly one.
    ok = []
    for bits in product((0,7),repeat=3):
        if all(census.support(7,4,5,[{v} for v in bits+(1,7,7,7)])):
            ok.append(bits)
    assert len(ok)==3 and all(sum(t)==7 for t in ok)
    print('odd cycle stalled as predicted, exactly-one relation checked on all eight inputs')


def grids():
    rng = Random(441193)
    live,units,al,cells,board = initial([0]*16)
    truth = [board(s) for s in covers(live,units,al)]
    counts = Counter()
    for i in range(400):
        grid = [x if rng.random()<.3 else 0 for x in rng.choice(truth)]
        if i%2:
            grid[rng.randrange(16)] = rng.randint(1,4)
        valid = {t for t in truth if all(x in (0,y) for x,y in zip(grid,t))}
        live,units,al,cells,board = initial(grid)
        live,al,_ = balance.reduce_events(live,units,al,deduce=census.deductions)
        assert {board(s) for s in covers(live,units,al)}==valid
        result = solve(grid,parity=True,balance=True,moments=True,census=True)
        counts[result['status']] += 1
        if result['status']=='sat':
            assert result['grid'] in valid
        if result['status']=='unsat':
            assert not valid
    print('400 small grids, every solution set preserved, combined',dict(counts))


def replay(h):
    board = puzzle(h)
    print('omitted',h,'side',board.side,'holes',len(board.holes))
    args,truth = scramble(board,1191+h)
    del board
    def compare(eqs):
        assert not balance.deductions(eqs)[0] and not moments.deductions(eqs)[0]
        fixed,links,proofs = census.deductions(eqs)
        assert len(proofs)==1 and len(proofs[0])==56-h
        assert len(fixed)==(49 if h==3 else 0)
        try:
            census.analyze(balance.canonical(eqs),links,[proofs[0]+proofs[0][:1]])
        except ValueError:
            pass
        else:
            raise AssertionError('accepted duplicate')
        return (fixed,links,proofs) if h==3 else census.construct(eqs)
    answer,_,_ = balance.strip(*args,deduce=compare)
    holes,rows,cols = args
    assert answer.keys()==holes and (answer==truth)==(h==3)
    seen_rows,seen_cols = defaultdict(set),defaultdict(set)
    for (r,c),t in answer.items():
        assert t not in seen_rows[r] and t not in seen_cols[c]
        seen_rows[r].add(t)
        seen_cols[c].add(t)
    assert seen_rows==rows and seen_cols==cols
    print('verified digits',len(answer),'previous moves 0, differs from construction in',
          sum(t!=truth[p] for p,t in answer.items()),'cells')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    witnesses()
    controls()
    cycles()
    for holes in ([3],[3]+[4]*7,[3]+[4]*31,[4]*8,[7]*8):
        chain(holes)
    grids()
    replay(3)
    replay(4)
