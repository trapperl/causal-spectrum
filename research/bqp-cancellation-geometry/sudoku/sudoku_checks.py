"""Reproduce the side quest. Run python -m sudoku.sudoku_checks from parent."""
from itertools import permutations, product
from random import Random
from .sudoku import start, structure, singles, read, reduce_grid, search, trial, multiply, bitlist

EXAMPLES = (
'530070000600195000098000060800060003400803001700020006060000280000419005000080079',
'100007090030020008009600500005300900010080002600004000300000010040000007007000300',
'800000000003600000070090200050007000000045700000100030001000068008500010090000400',
'000000010400000000020000000000050407008000300001090000300400200050100000000806000',
'000000907000420180000705026100904000050000040000507009920108000034059000507000000',
'005300000800000020070010500400005300010070006003200080060500009004000030000009700',
'000000000000003085001020000000507000004000100090000000500000073002010000000040009'
)


def valid(ans,grid):
    n = int(len(ans)**0.5)
    b = int(n**0.5)
    assert all(not v or v==x for x,v in zip(ans,grid,strict=True))
    for row in (ans,tuple(ans[r*n+c] for c in range(n) for r in range(n)),
                tuple(ans[(i*b+j)*n+k*b+l] for i in range(b) for k in range(b)
                      for j in range(b) for l in range(b))):
        assert all(set(row[i:i+n])==set(range(1,n+1)) for i in range(0,len(row),n))


def panel():
    print('case clues singles quadratic plain_probes algebra_probes count_plain count_algebra unique_solution')
    for i,s in enumerate(EXAMPLES):
        grid = tuple(map(int,s))
        n,live = start(grid)
        ans, = search(n,live)
        valid(ans,grid)
        sol = start(ans)[1]
        count = [0],[0]
        results = [singles(n,live),reduce_grid(n,live,[])]
        for j in (0,1):
            results.append(trial(n,live,[],count[j],products=bool(j)))
        for mask in results:
            assert mask & sol == sol
        print(i+1,sum(bool(x) for x in grid),*(r.bit_count() for r in results),
              count[0][0],count[1][0],''.join(map(str,ans)),flush=True)


def tiny():
    rng = Random(41)
    for k in range(1,13):
        for _ in range(200):
            a,b = (rng.randrange(1 << (k+1)) for _ in range(2))
            x = rng.randrange(1 << (k+1)) | 1
            y = x
            index = k+1
            for i in range(1,k+1):
                for j in range(i+1,k+1):
                    y |= ((x>>i) & (x>>j) & 1) << index
                    index += 1
            assert ((multiply(a,b,k)&y).bit_count()&1) == (
                (a&x).bit_count() & (b&x).bit_count() & 1)
    boards = []
    for rows in product(permutations(range(1,5)),repeat=4):
        if not all(len(set(col))==4 for col in zip(*rows)):
            continue
        if all(len(set(rows[i][j:j+2]+rows[i+1][j:j+2]))==4
               for i in (0,2) for j in (0,2)):
            boards.append(sum(rows,()))
    assert len(boards)==288
    for i in range(300):
        base = rng.choice(boards)
        grid = [x if rng.randrange(4)==0 else 0 for x in base]
        if i%2:
            grid[rng.randrange(16)] = rng.randrange(1,5)
        n,l = start(grid)
        possible = [b for b in boards if all(not d or b[j]==d for j,d in enumerate(grid))]
        assert set(search(n,l,289))==set(possible)
        result = trial(n,l,[],[0])
        for b in possible:
            assert start(b)[1] & ~result == 0
        if read(n,result):
            assert possible == [read(n,result)]
    print('2400 product checks, 288 complete small grids, 300 partial 4x4 comparisons passed')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    tiny()
    panel()
