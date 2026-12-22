"""Audit the reduction against the original joint compiler and exact cover."""
from collections import Counter
from itertools import combinations
from types import SimpleNamespace

from joint_compiler import combine
from parity_sets import find_parities, verifies
from predictive_compiler import _product
from .nonlinear import Answer, evaluate, minimum, packing, prepare, solve
from .sudoku import bitlist, search, start
from .sudoku_checks import EXAMPLES, valid


def mixed():
    # Every subset of the seven 2-planes in three dimensions.
    planes = sorted({tuple(sorted((x, y, x ^ y)))[:2]
                     for x, y in combinations(range(1, 8), 2)})
    assert len(planes) == 7
    hist = Counter()
    for subset in range(128):
        pairs = [p for i, p in enumerate(planes) if (subset >> i) & 1]
        checks = [_product(tuple(bitlist(a)), tuple(bitlist(b))) for a, b in pairs]
        _, joint = combine(SimpleNamespace(phase=(), live=7, checks=checks))
        oracle = find_parities(joint, 3, probes=None)
        result = minimum(pairs, 3)
        d = len(result)
        assert oracle.status == 'minimum' and len(oracle.forms) == d
        assert verifies(joint, result) and verifies(joint, packing(pairs))
        assert d <= len(packing(pairs)) <= 2*d
        if d:
            assert minimum(pairs, d-1) is None
        hist[d] += 1
    print('All 128 plane collections match mixed-selector optimization', dict(hist))


def boards():
    # Filter the entire set of order-four completions by the clues.
    boards = search(*start((0,)*16), limit=289)
    assert len(set(boards)) == len(boards) == 288
    for b in boards:
        valid(b, (0,)*16)
    masks = [start(b)[1] for b in boards]
    hist = Counter()
    for cells in combinations(range(16), 4):
        grid = tuple(x if i in cells else 0 for i, x in enumerate(boards[0]))
        fits = [mask for b, mask in zip(boards, masks) if all(b[i] == grid[i] for i in cells)]
        possible, forced = 0, fits[0]
        for mask in fits:
            possible |= mask
            forced &= mask
        system = prepare(grid)
        controls = minimum(system.planes, system.dimension)
        hist[len(controls)] += 1
        answer = evaluate(system, controls)
        assert answer == Answer(len(fits), possible, forced)
    print('Counts, possible and forced placements for all 1820 four-clue subsets of one grid')
    print('Minimum controls by frequency', dict(sorted(hist.items())))
    assert solve((1, 1) + (0,)*14) == Answer(0, 0, 0)
    assert solve((0,)*16, limit=0) is None
    print('Contradiction and insufficient budget distinguished')
    print('Original examples, lower and upper bounds for the fixed product representation')
    for i, text in enumerate(EXAMPLES, 1):
        grid = tuple(map(int, text))
        s = prepare(grid)
        greedy = packing(s.planes)
        print(i, len(greedy)//2, len(greedy))
        if not greedy:
            ans = solve(grid, 0)
            solution, = search(*start(grid))
            mask = start(solution)[1]
            assert ans == Answer(1, mask, mask)
        else:
            assert minimum(s.planes, len(greedy)//2 - 1) is None


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    mixed()
    boards()
