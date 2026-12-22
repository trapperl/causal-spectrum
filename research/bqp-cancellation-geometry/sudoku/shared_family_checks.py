"""Run integer projection on an ordinary Sudoku specified by its missing digits."""
from collections import defaultdict
from random import Random
from .arithmetic import strip
from .shared_family import network, puzzle


def check():
    for m in range(2, 9):
        edges, stars = network(m)
        assert len(edges) == 6*m**3 and len(stars) == 3*m**3
        for v, star in enumerate(stars):
            assert sorted(s for _, s in star) == [-1, -1, 1, 1]
            for e, s in star:
                assert edges[e][int(s < 0)] == v
    print('Network incidence and balance checks passed for m = 2 through 8')
    board, flags = puzzle(2)
    rows, cols = defaultdict(set), defaultdict(set)
    for i, j in board.holes:
        a = board.latin(i, j)
        rows[i].add(a)
        cols[j].add(a)

    rng = Random(919)
    def permute(keys):
        keys = sorted(keys)
        return dict(zip(keys, rng.sample(keys, len(keys))))

    rp, cp = permute(rows), permute(cols)
    colors = permute(set().union(*rows.values()))
    # The solver receives neither orientation information nor the switches.
    result, periods, stats = strip(
        {(rp[i], cp[j]) for i, j in board.holes},
        {rp[i]: {colors[c] for c in s} for i, s in rows.items()},
        {cp[i]: {colors[c] for c in s} for i, s in cols.items()})
    assert len(result) == len(board.holes)
    assert all(result[rp[i], cp[j]] == colors[board.latin(i, j)] for i, j in board.holes)
    found = [periods.get((rp[i], cp[j//board.box])) for i, j in flags]
    assert found == [None, 2, 3]
    print('m = 2, three flags, directly detected periods', found)
    print('Relabeled strip, all placements verified', stats)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    check()
