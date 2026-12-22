"""Exact-cover DAG checks, including an unbounded family of independent rectangles."""
from random import Random
from .shared import solve, Answer
from .sudoku import start, search
from .sudoku_checks import EXAMPLES, valid


def rectangles(b):
    if b < 2 or b & (b-1):
        raise ValueError('expected power of two at least 2')
    n = b*b
    grid = []
    for r in range(n):
        band, i = divmod(r, b)
        for c in range(n):
            stack, j = divmod(c, b)
            hole = j == band and i//2 == stack//2
            grid.append(0 if hole else 1+b*(i ^ stack)+(band ^ j))
    return tuple(grid)


def verify():
    for b in (2, 4, 8, 16):
        grid = rectangles(b)
        n = b*b
        run = solve(grid)
        a = run.answer
        assert a.count == 1 << (n//2)
        assert a.forced.bit_count() == n*n-2*n and a.possible.bit_count() == n*n+2*n
        assert (run.states, run.hits, run.peak) == (1+7*n//2, n//2, 2)
        print('side', n, 'count', a.count, 'states', run.states, 'merges', run.hits)
    assert solve(rectangles(2), limit=1).answer is None
    assert solve((1, 1) + (0,)*14).answer == Answer(0, 0, 0)
    rng = Random(712)
    boards = search(*start((0,)*16), limit=289)
    assert len(boards) == 288
    for test in range(200):
        grid = [d if rng.randrange(4)==0 else 0 for d in rng.choice(boards)]
        if test % 2:
            grid[rng.randrange(16)] = rng.randrange(1, 5)
        masks = [start(b)[1] for b in boards if all(not x or x==y for x,y in zip(grid,b))]
        possible, forced = 0, masks[0] if masks else 0
        for mask in masks:
            possible |= mask
            forced &= mask
        for project in (False, True):
            assert solve(grid, project=project).answer == Answer(len(masks), possible, forced)
    print('Both modes match filtering 288 completions on 200 partial grids')
    for i, text in enumerate(EXAMPLES, 1):
        grid = tuple(map(int, text))
        solution, = search(*start(grid))
        valid(solution, grid)
        target = start(solution)[1]
        run = solve(grid)
        assert run.answer == Answer(1, target, target)
        assert run.states + run.hits == run.arcs+1
        print('archive', i, 'states', run.states, 'merges', run.hits,
              'direct conflicts', run.dead, 'peak', run.peak)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    verify()
