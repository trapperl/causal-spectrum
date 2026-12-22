"""Exact counts, witnesses, small exhaustive controls and separate fallback tests."""
from collections import Counter
from math import isqrt
from random import Random
from . import bands, complete, trellis
from .shared_checks import rectangles
from .sudoku import start, search
from .sudoku_checks import valid, EXAMPLES


def tiny():
    full = search(*start((0,)*16),limit=289)
    assert len(set(full))==288
    reference = full[0]
    # Count extending boards for every mask by a superset zeta transform.
    expected = [0]*65536
    for board in full:
        agreement = sum(1<<i for i,v in enumerate(board) if v==reference[i])
        expected[agreement] += 1
    for j in range(16):
        for s in range(65536):
            if not s>>j&1:
                expected[s] += expected[s|(1<<j)]
    stats = Counter()
    for s,count in enumerate(expected):
        g = tuple(d if s>>i&1 else 0 for i,d in enumerate(reference))
        report = trellis.count(g)
        assert report.count==count and len(set(report.solutions))==min(2,count)
        assert report.peak<=1<<report.width
        for sol in report.solutions:
            valid(sol,g)
        stats['unique' if count==1 else 'multiple'] += 1
    print('all 65536 clue subsets of one 4x4 solution, exact counts',dict(stats))
    rng = Random(8081)
    stats = Counter()
    for i in range(1000):
        g = [d if rng.randrange(3)==0 else 0 for d in rng.choice(full)]
        if i%2:
            g[rng.randrange(16)] = rng.randrange(1,5)
        good = [a for a in full if all(not x or x==v for x,v in zip(g,a))]
        t = trellis.count(g)
        assert t.count==len(good)
        for cap in (0,1,4096):
            report = complete.solve(g,state_limit=cap,algebra=cap!=0)
            assert len(report.solutions)==min(2,len(good))
            assert set(report.solutions)<=set(good)
            assert report.count in (None,len(good))
        stats[report.status] += 1
    print('1000 additional boards at three budgets',dict(stats))
    for g in ((),[0]*9,[1]*15,[True]*16,[5]*16):
        try:
            complete.solve(g)
        except ValueError:
            continue
        raise AssertionError('bad input accepted')
    assert complete.solve([0]).solutions==((1,),)
    assert complete.parse('....\n1234\n....\n....')==complete.parse('[[0,0,0,0],[1,2,3,4],[0,0,0,0],[0,0,0,0]]')
    print('invalid shapes and values rejected, singleton and input formats verified')


def wide():
    for b in (2,4,8,16):
        grid = rectangles(b)
        run = trellis.count(grid)
        assert run.count==1<<(b*b//2) and run.states==1
        assert run.binary==2*b*b and len(set(run.solutions))==2
        for a in run.solutions:
            valid(a,grid)
        print('side',b*b,'binary cells',run.binary,'free bits',run.free,
              'completions',run.count,'stored trellis states',run.states)
    g = (0,)*16
    a = trellis.count(g)
    u = trellis.count(g,prune=False,limit=16384)
    assert a.count==288 and u.count is None and a.states<u.states
    assert trellis.count(g,limit=1).count is None
    print('empty 4x4, width',a.width,'peak',a.peak,'states',a.states,
          'without suffix test hit layer cap',u.peak)
    for n in (4,9,16,25,36,64):
        b = isqrt(n)
        full = tuple(1+(r*b+r//b+c)%n for r in range(n) for c in range(n))
        for offset in range(b):
            given = tuple(v if i//(b*n)<offset else 0 for i,v in enumerate(full))
            for grid in (given,bands.transpose(given,n)):
                res = complete.solve(grid)
                assert res.status=='multiple' and res.nodes==0
                for a in res.solutions:
                    valid(a,grid)
        print('side',n,'band and stack extensions',2*b,'verified')
    rng = Random(5276)
    for _ in range(60):
        ref = rng.choice(search(*start((0,)*16),limit=289))
        g = list(ref[:8]) + [0]*8
        g[rng.randrange(8)] = 0
        res = complete.solve(g)
        assert res.method=='projection + flow' and res.status=='multiple' and res.nodes==0
        for a in res.solutions:
            valid(a,g)
    print('60 partly filled bands plus blank bands verified')


def fallback():
    many = tuple(int(i in (0,30,60)) for i in range(81))
    one = tuple(map(int,EXAMPLES[2]))
    zero = tuple(map(int,'531070000'+EXAMPLES[0][9:]))
    for g,k in ((one,1),(many,2),(zero,0)):
        res = complete.solve(g,state_limit=1,algebra=False)
        assert len(res.solutions)==k
        for a in res.solutions:
            valid(a,g)
        if k:
            assert res.method=='exact cover'
        print('low budget',res.status,res.method,'nodes',res.nodes)
    # A legal but non-extendible candidate with no immediate singles contradiction.
    for i,d in enumerate(one):
        if d:
            continue
        g = one[:i]+(1,)+one[i+1:]
        if not bands.masks(g,9,3):
            continue
        res = complete.solve(g,state_limit=0,algebra=False)
        if res.method=='exact cover' and res.status=='impossible':
            assert search(*start(g))==[]
            print('impossible after branching',''.join(map(str,g)),'nodes',res.nodes)
            break
    else:
        raise AssertionError('missing impossible search case')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    tiny()
    wide()
    fallback()
