"""Independent controls for the monotone reduction and its solvable promise."""
from collections import Counter
from itertools import permutations,product
from random import Random

from . import bands,matching_projection as mp
from .sudoku_checks import valid


def graph(n,mask):
    return [[j for j in range(n) if mask>>(i*n+j)&1] for i in range(n)]


def brute(adj):
    return {p for p in permutations(range(len(adj))) if all(j in adj[i] for i,j in enumerate(p))}


def latin_control():
    # Enumerate every 4x4 Latin square in the variable columns, independently of lift.
    squares = []
    for rows in product(permutations(range(1,5)),repeat=4):
        if all(len(set(col))==4 for col in zip(*rows)):
            squares.append(rows)
    assert len(squares)==576
    for mask in range(16):
        adj = graph(2,mask)
        clues = mp.puzzle(adj)
        found = set()
        for rows in squares:
            if all(clues[i*16+j*4] in (0,rows[i][j]) for i,j in product(range(4),repeat=2)):
                found.add(tuple(row.index(1) for row in rows[:2]))
        assert found==brute(adj)
    print('All 576 Latin squares of order 4, exact projections on all 16 graphs')


def lifts():
    for m in range(1,7):
        count = 0
        for perm in permutations(range(m)):
            # Strongest compatible clue pattern for this matching.
            grid = mp.puzzle([[j] for j in perm])
            answer = mp.lift(perm)
            valid(answer,grid)
            assert mp.project(answer)==perm
            count += 1
        print('Graph side',m,'Sudoku side',4*m*m,'verified all',count,'lifts')


def promise(n):
    cases = Counter()
    near = set()
    rejected = []
    empty = mp.puzzle(mp.augment(graph(n,0)))
    q = 2*(n+1)
    side = q*q
    query = n*side+n*q
    for mask in range(1<<(n*n)):
        adj = graph(n,mask)
        extended = mp.augment(adj)
        grid = mp.puzzle(extended)
        assert bands.masks(grid,side,q) and not grid[query]
        assert {i for i,(x,y) in enumerate(zip(empty,grid)) if x!=y}=={
            i*side+j*q for i,row in enumerate(adj) for j in row}
        matchings = brute(extended)
        good = brute(adj)
        assert {p[:-1] for p in matchings if p[-1]==n}==good
        for edge,wanted in ((None,matchings),((n,n),good)):
            answer = mp.solve(grid,edge)
            assert bool(answer)==bool(wanted)
            if answer:
                valid(answer,grid)
                assert mp.project(answer) in matchings
                if edge:
                    assert answer[query]==1
        if good:
            cases['supported'] += 1
        elif matchings:
            cases['unsupported'] += 1
            near.add(mask)
        else:
            cases['outside promise'] += 1
            rejected.append(mask)
    # Each infeasible input adds clues to some feasible negative instance.
    assert all(any(mask&larger==mask for larger in near) for mask in rejected)
    print('Original graph side',n,dict(cases),'all outside-promise cases covered')


def larger():
    rng = Random(615)
    n = 10
    for deficit in (0,1,2):
        adj = [list(range(n-deficit)) for _ in range(n)]
        rng.shuffle(adj)
        for row in adj:
            rng.shuffle(row)
        grid = mp.puzzle(mp.augment(adj))
        ordinary = mp.solve(grid)
        pinned = mp.solve(grid,(n,n))
        assert bool(ordinary)==(deficit<=1) and bool(pinned)==(deficit==0)
        for board in (ordinary,pinned):
            if board:
                valid(board,grid)
        print('Sudoku side',4*(n+1)**2,'deficit',deficit,'solvable',bool(ordinary),
              'query feasible',bool(pinned))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    latin_control()
    lifts()
    for n in (1,2,3):
        promise(n)
    larger()
