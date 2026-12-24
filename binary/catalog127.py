"""127. Can each command read 24 grains in the same fully free 48-cell row?

No anchor can fit here. Try cheap periodic masks, then search the remainder
to exhaustion using forbidden paths. This catalogue never uses the study
scheduler, a generated world, any response, or any scoring seed.
"""
from functools import lru_cache
from itertools import combinations, product
import json
from math import gcd

from theorem127 import criterion


N = 48
PAIRS = tuple(combinations([d for d in range(-6, 7) if d], 2))
ALL = (1 << N)-1


def _sites(n, mask):
    return [i for i in range(n) if mask >> i & 1]


def _valid(n, mask, a, b):
    return (mask.bit_count() == n//2 and criterion(n, a, _sites(n, mask))
            and criterion(n, b, _sites(n, ~mask)))


@lru_cache(maxsize=256)
def _forbidden(n, shifts, empty):
    """Necessary restrictions only. Exact graph checks cover longer paths.

    If i, i+d, ... send along shifts p and q=p+d, their edges form a path.
    The senders and both endpoint cells cannot all be occupied on one board.
    A short cycle is forbidden even without occupied endpoints.

    Each of 24 edges needs one empty cell in its tree. With only 24 empty
    cells, none can be isolated. Thus j, j-p, j-q cannot all be empty.
    """
    p, q = shifts
    d = q-p
    length = n//gcd(d, n)
    def bit(j):
        return 1 << (j % n)
    patterns = set()
    for i in range(n):
        if empty:
            patterns.add(bit(i) | bit(i-p) | bit(i-q))
            continue
        sources = 0
        for k in range(1, min(3, length)+1):
            sources |= bit(i+(k-1)*d)
            if k == length:
                patterns.add(sources)
            else:
                patterns.add(sources | bit(i+p) | bit(i+p+k*d))
    ordered = sorted(patterns)
    return [tuple(m for m in ordered if m & bit(i)) for i in range(n)]


def solve(n, a, b):
    """Return a verified split or None after all possible splits are excluded."""
    if n % 2 or n < 4:
        raise ValueError('Expected even row length >= 4')
    all_sites = (1 << n)-1
    def clauses(x, y):
        # Occupied in x means empty in y.
        return {1 << i: own+other for i, (own, other) in
                enumerate(zip(_forbidden(n, x, False), _forbidden(n, y, True), strict=True))}
    avoid = clauses(a, b), clauses(b, a)

    def visit(left, right, changed):
        sides = [left, right]
        while changed:
            bit = changed & -changed
            changed ^= bit
            k = 0 if bit & sides[0] else 1
            for pattern in avoid[k][bit]:
                if pattern & sides[1-k]:
                    continue
                missing = pattern & ~sides[k]
                if not missing:
                    return None
                # One unassigned site left in a forbidden monochromatic set.
                if missing & (missing-1) == 0:
                    sides[1-k] |= missing
                    changed |= missing
            if max(m.bit_count() for m in sides) > n//2:
                return None
        left, right = sides
        free = all_sites ^ (left | right)
        if not free:
            return left if _valid(n, left, a, b) else None
        bit = free & -free
        return visit(left | bit, right, bit) or visit(left, right | bit, bit)

    # Every balanced cyclic coloring has a left-to-right transition. Rotate
    # that transition to columns 0 and 1. This fixes no relative geometry.
    return visit(1, 2, 3)


def _periodic():
    known = {}
    for period in (2, 4, 6, 8, 12):
        for tail in combinations(range(1, period), period//2-1):
            columns = (0, *tail)
            if any(tuple(sorted((i-j) % period for i in columns)) <= columns for j in tail):
                continue
            left = [i for i in range(N) if i % period in columns]
            right = [i for i in range(N) if i % period not in columns]
            allowed = [[pair for pair in PAIRS if criterion(N, pair, side)] for side in (left, right)]
            mask = sum(1 << i for i in left)
            for key in product(*allowed):
                known.setdefault(key, mask)
    return known


def catalog():
    """Table indices refer to masks of command 0. The other board is the complement."""
    entries = _periodic()
    early = len(entries)
    for i, a in enumerate(PAIRS):
        for b in PAIRS[i:]:
            if (a, b) not in entries:
                mask = solve(N, a, b)
                entries[a, b] = mask
                entries[b, a] = None if mask is None else ALL ^ mask
    masks = sorted({m for m in entries.values() if m is not None})
    index = {m: i for i, m in enumerate(masks)}
    index[None] = -1
    yes = 0
    for a, b in product(PAIRS, repeat=2):
        m = entries[a, b]
        if (m is None) != (entries[b, a] is None):
            raise ValueError('Asymmetric feasibility', a, b)
        if m is not None:
            if not _valid(N, m, a, b):
                raise ValueError('Invalid split', a, b, m)
            yes += 1
    return dict(cells=N, pairs=[list(p) for p in PAIRS], ordered=len(entries),
                possible=yes, impossible=len(entries)-yes, short_period=early,
                key='Row and column index command 0 and 1 pairs. -1 means impossible. '
                    'Otherwise index masks, hex with bit i for column i on board 0. Board 1 is its complement.',
                masks=[f'{m:012x}' for m in masks],
                table=[[index[entries[a, b]] for b in PAIRS] for a in PAIRS])


if __name__ == '__main__':
    print(json.dumps(catalog(), sort_keys=True, separators=(',', ':')))
