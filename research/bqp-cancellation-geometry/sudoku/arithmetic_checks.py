"""Run from the parent folder using python -m sudoku.arithmetic_checks."""
from collections import Counter
from itertools import combinations, permutations, product
from math import gcd
from pathlib import Path
from random import Random
from .arithmetic import Inconsistent, project, parameterize, integers, solve
from .sudoku import singles, read, start, search, bitlist, structure
from .sudoku_checks import EXAMPLES, valid


def minors(a):
    """Independent tiny-matrix check. Return rank and gcd of full-rank minors."""
    n,m = len(a),len(a[0])
    for k in range(min(n,m),0,-1):
        common = 0
        for rows in combinations(a,k):
            for cols in combinations(range(m),k):
                det = 0
                for p in permutations(cols):
                    sign = 1
                    for i,j in combinations(range(k),2):
                        if p[i]>p[j]:
                            sign *= -1
                    for i,j in enumerate(p):
                        sign *= rows[i][j]
                    det += sign
                common = gcd(common,det)
                if common==1:
                    return k,1
        if common:
            return k,common
    return 0,1


def matrices():
    rng = Random(932218)
    for _ in range(600):
        n,m = rng.randint(1,4),rng.randint(1,5)
        a = [[rng.randint(-6,6) for j in range(m)] for i in range(n)]
        x = [rng.randint(-5,5) for j in range(m)]
        b = [sum(v*t for v,t in zip(row,x)) for row in a]
        eqs = [(dict(enumerate(row)),c) for row,c in zip(a,b)]
        forms = parameterize(m,eqs)
        rank,den = minors(a)
        assert len(set().union(*(f for f,c in forms.values())))==m-rank
        for row,c in zip(a,b):
            assert sum(v*forms[j][1] for j,v in enumerate(row))==c
            for h in range(m):
                assert sum(v*forms[j][0].get(h,0) for j,v in enumerate(row))==0
        ans = project(m,eqs)
        for j in range(m):
            r,num = minors([row[:j]+row[j+1:] for row in a])
            g = 0 if r<rank else num//den
            assert ans[j]==(x[j]%g if g else x[j],g)
        bad = [rng.randint(-6,6) for i in range(n)]
        expected = minors([row+[c] for row,c in zip(a,bad)])==(rank,den)
        try:
            project(m,[(dict(enumerate(row)),c) for row,c in zip(a,bad)])
            assert expected
        except Inconsistent:
            assert not expected
    print('600 integer matrices passed projection, substitution and feasibility checks')
    # 4*y=2*x is invisible to tests of x over every prime field.
    assert project(2,[({0:2,1:-4},0)])=={0:(0,2),1:(0,1)}
    print('2x=4y gives x even, y unrestricted')


def small():
    rng = Random(248)
    boards = search(*start((0,)*16),289)
    assert len(boards)==288
    for i in range(300):
        g = [x if rng.randrange(5)==0 else 0 for x in rng.choice(boards)]
        if i%2:
            g[rng.randrange(16)] = rng.randrange(1,5)
        possible = [b for b in boards if all(d==0 or b[j]==d for j,d in enumerate(g))]
        left = integers(*start(g),Counter())
        for answer in possible:
            assert start(answer)[1]&~left==0
        if read(4,left):
            assert possible==[read(4,left)]
    print('300 partial 4x4 grids kept every valid completion')


def obstruction():
    # Use a homogeneous direction to change a single indicator by one.
    # Verify against the original groups rather than against the echelon rows.
    from .arithmetic import bezout
    grid = tuple(map(int,EXAMPLES[1]))
    n,live = start(grid)
    solution, = search(n,live)
    filled = start(solution)[1]
    live = singles(n,live)
    groups = [g&live for g in structure(n)[0]]
    bits = list(bitlist(live))
    base = [int(bool(filled & b)) for b in bits]
    eqs = [({i:1 for i,b in enumerate(bits) if b&g},1) for g in groups]
    forms = parameterize(len(bits),eqs)
    checked = 0
    for i,b in enumerate(bits):
        if groups[(b.bit_length()-1)//n]==b:
            continue
        delta = {}
        g = 0
        for j,v in forms[i][0].items():
            g,s,t = bezout(g,v)
            delta = {h:c*s for h,c in delta.items()}
            delta[j] = t
            if g==1:
                break
        assert g==1
        direction = [sum(a*delta.get(h,0) for h,a in forms[k][0].items())
                     for k in range(len(bits))]
        for value in (0,1):
            witness = [a+(value-base[i])*d for a,d in zip(base,direction)]
            assert witness[i]==value
            assert all(sum(witness[j] for j in row)==1 for row,_ in eqs)
            checked += 1
    assert checked==432
    print('First set, puzzle 2, 216 undecided indicators, 432 integer witnesses verified')


def panel():
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    counts = Counter()
    for name,lines in [('first',EXAMPLES),('fresh',[l.split()[-2] for l in fresh])]:
        print('set case singles_left integer_left periods outer inner final')
        for i,line in enumerate(lines,1):
            g = tuple(map(int,line))
            simple = singles(*start(g))
            answer, = search(*start(g))
            valid(answer,g)
            status,result,stats = solve(g)
            assert status=='solved' and result==answer
            if name=='fresh':
                assert ''.join(map(str,answer))==fresh[i-1].split()[-1]
            left = integers(*start(g),Counter())
            assert left & start(answer)[1]==start(answer)[1]
            counts['singles'] += int(simple.bit_count()==81)
            counts['integer'] += int(left.bit_count()==81)
            counts['combined'] += int(result==answer)
            print(name,i,simple.bit_count(),stats['remaining'],stats['periods'],
                  stats['outer'],stats['inner'],status,flush=True)
    print('Totals',dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    matrices()
    small()
    obstruction()
    panel()
