"""Finite checks of section 2 of strategy_verdict.md, using only Python 3.10+.

Enumerate the component's input words, not its compiled Sudoku grids.
The polynomial identity and the asymptotic reduction are proved in the note.
"""

from collections import Counter
from itertools import product


def check(r):
    missing = 1 << (r - 1)
    cube = set(range(1 << r))
    even = {word for word in cube if word.bit_count() % 2 == 0}
    baseline = None
    for table in product((0, 1), repeat=4):  # All functions on two bits.
        counts = Counter()
        first = set()
        for w, u, t, z in product(range(4), range(2), range(2), range(missing)):
            if u == 0:
                y = (z << 1) | ((z.bit_count() % 2) ^ (t & table[w]))
                first.add(y)
            else:
                v = (z << 1) | t
                y = 0 if v == missing else v
            counts[y] += 1
        assert first == (cube if any(table) else even)
        assert set(counts) == (cube if any(table) else cube - {missing})
        assert counts.total() == 2 ** (2 + r + 1)
        # A mask selects the coordinates that are retained.
        projections = []
        for mask in range((1 << r) - 1):
            projected = Counter()
            for y, multiplicity in counts.items():
                projected[y & mask] += multiplicity
            projections.append(projected)
        if baseline is None:
            baseline = projections
        assert projections == baseline
    print(f"r={r}: 16 truth tables, {len(baseline)} proper coordinate subsets each")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for width in range(2, 8):
        check(width)
