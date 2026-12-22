"""Verify signed marginal witnesses, the compiled examples and negative controls."""
from collections import Counter
from itertools import combinations, product
from random import Random

from .capacity import bottlenecks, puzzle, scramble, solve


def delete(table,i):
    out = Counter()
    for t,v in table.items():
        out[t[:i]+t[i+1:]] += v
    return Counter({t:v for t,v in out.items() if v})


def weights(n,k):
    """All subsets of at most k free pigeons. T_s = s(s+1)/2 holes at size s."""
    family = {():Counter({():1})}
    for s in range(1,k+1):
        for subset in combinations(range(n),s):
            w = Counter()
            for i in range(s):
                target = family[subset[:i]+subset[i+1:]]
                residual = target.copy()
                residual.subtract(delete(w,i))
                new_hole = s*(s-1)//2+i
                for t,v in residual.items():
                    if v:
                        assert new_hole not in t
                        w[t[:i]+(new_hole,)+t[i:]] += v
            assert sum(w.values())==1
            assert all(len(set(t))==s and max(t)<s*(s+1)//2 for t in w)
            for i in range(s):
                assert delete(w,i)==family[subset[:i]+subset[i+1:]]
            family[subset] = w
    return family


def signed():
    # h=16 with 2 pigeons pinned by one test and 4 by a queried pair.
    # The remaining 11 pigeons have only 10 holes.
    f = weights(11,4)
    assert any(v<0 for w in f.values() for v in w.values())
    print('11 free pigeons, 10 free holes, tables',len(f),
          'checked marginals',sum(map(len,f)))
    # Directly evaluate all hole squares (1 - sum_i X_ij)^2.
    # For each j, diagonal and cross terms use compatible one- and two-pigeon tables.
    squares = []
    for j in range(10):
        total = 1-sum(f[i,][j,] for i in range(11))
        total += 2*sum(f[a,b][j,j] for a,b in combinations(range(11),2))
        squares.append(total)
    assert sum(squares)==-1
    print('Signed square values',squares,'sum',sum(squares))


def controls():
    # A connected path is not necessarily a clique.
    rows = [(1,2,3,4),(1,5,6,7),(1,8,9,10)]
    edges = [(2,5),(5,8),(8,3),(3,6),(6,9),(9,4),(4,7),(7,10)]
    assert not list(bottlenecks(rows+[(x,y,i+11) for i,(x,y) in enumerate(edges)]))
    rng = Random(615784)
    checked = found = 0
    for case in range(300):
        # Small signed systems, each with at least one known solution.
        n = 8
        bits = [None]+[rng.randrange(2) for i in range(n)]
        eqs = []
        for i in range(rng.randrange(3,10)):
            ids = rng.sample(range(1,n+1),rng.randrange(2,6))
            eqs.append([x if bits[x]==int(j==0) else -x for j,x in enumerate(ids)])
        if case%2:
            # Randomly signed and renamed two-demand, one-capacity examples.
            c,a,b,d,e,f,g,u = [i*rng.choice([-1,1]) for i in rng.sample(range(1,9),8)]
            eqs = [(c,a,b,d),(c,e,f,g)]+[(x,y,u) for x in (a,b,d) for y in (e,f,g)]
        facts = [lit for lit,_,_ in bottlenecks(eqs)]
        found += len(facts)
        for assignment in product((0,1),repeat=n):
            def holds(x):
                return assignment[abs(x)-1]==int(x>0)
            if all(sum(map(holds,g))==1 for g in eqs):
                assert all(map(holds,facts))
                checked += 1
    assert found>=150
    print('300 signed systems, satisfying assignments',checked,'facts',found)


def compiled():
    for h in (4,8,16):
        board,flag = puzzle(h)
        assert board.cell(*flag)==0 and board.cell(*flag,solved=True)==1
        data,target = scramble(board,471)
        direct,prior,raw = solve(*data,join=False)
        assert prior==0 and raw==[(h+1,h)] and direct==target
        got,prior,certs = solve(*data)
        assert prior==0 and certs==[(h+1,h)] and got==target
        print('h',h,'box side',board.box,'linear fixed',prior,
              'demand/capacity',certs,'without joining',len(direct),'with joining',len(got))
    for h in (8,16):
        from .thirds import groups
        board,_ = puzzle(h,chain=True)
        data,target = scramble(board,471)
        d,_ = groups(*data)
        width = max(map(len,d.long))
        assert width==3
        del d
        blocked,prior,initial = solve(*data,join=False)
        assert prior==0 and not blocked and not initial
        got,prior,certs = solve(*data)
        assert certs==[(h+1,h)] and got==target
        print('Chained',h,'width',width,'without joining',len(blocked),
              'after joining',certs,'all blanks verified',len(got))
    for h in (4,8):
        board,_ = puzzle(h,balanced=True)
        data,_ = scramble(board,471)
        got,prior,certs = solve(*data)
        assert not got and not certs
        print('Balanced',h,'no capacity move')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    signed()
    controls()
    compiled()
