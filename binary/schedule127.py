"""127. Assign one shared origin and separate all other binary measurements."""

import numpy as np

import scope_coloring as coloring
import scope_parity as parity


N = coloring.N
ALL = (1 << N)-1
LIMIT = 50000


def _bits(m):
    while m:
        bit = m & -m
        yield bit.bit_length()-1
        m ^= bit


def _blocked(selected, options, available):
    """Return impossible additions, or None if the present set already fails.

    Collapse initially occupied vertices to a common root. Each grain adds
    one edge between its possible landings. An independent reading requires
    a forest after the collapse. Adding i both occupies i and adds its edge.
    """
    parent = list(range(N+1))
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in _bits(selected):
        parent[i] = N
    for i in _bits(selected):
        x, y = options[i]
        a, b = root(x), root(y)
        if a == b:
            return None
        if a == N:
            a, b = b, a
        parent[a] = b
    impossible = 0
    for i in _bits(available):
        c = root(i)
        x, y = options[i]
        a, b = root(x), root(y)
        if c == N or a == b or (a == N and b == c) or (b == N and a == c):
            impossible |= 1 << i
    return impossible


def _options(shifts):
    return tuple(tuple(((i+p) % N, (i+q) % N) for i in range(N)) for p, q in shifts)


def _search(row, options, shared, budget):
    """Exact binary partition search unless the explicit node bound interrupts."""
    # A full row with no anchor is invariant under cyclic translation.
    # Both panels must contain 24 grains, so position 0 may be put on A.
    def visit(a, b):
        if not budget[0]:
            raise TimeoutError('Partition search node cap')
        budget[0] -= 1
        while True:
            left = row & ~(a | b)
            no_a = _blocked(a, options[0], left)
            no_b = _blocked(b, options[1], left)
            if no_a is None or no_b is None or no_a & no_b:
                return None
            if not left:
                return a, b
            if not (no_a | no_b):
                break
            a |= no_b
            b |= no_a
        # Try the less populated panel first, in fixed column order.
        bit = left & -left
        choices = ((a | bit, b), (a, b | bit))
        for pair in choices[::1 if a.bit_count() <= b.bit_count() else -1]:
            solution = visit(*pair)
            if solution is not None:
                return solution
        return None

    if shared & ~row or (row.bit_count()+shared.bit_count() > N):
        return None
    return visit(shared or int(row == ALL), shared)


def _assign(rows, shifts, budget):
    if all(row in (0, ALL) for row in rows):
        # Every occupied row needs 48 readings even before repeating one.
        return None, dict(reason='no room for anchor', row=None)
    options = _options(shifts)
    partitions = [None]*N
    # Decodability is preserved on deletion. Reuse a compatible split of a
    # denser row even if its free set is not identical.
    previous = []
    for r in sorted(range(N), key=lambda i: -rows[i].bit_count()):
        sites = rows[r]
        for a, b in previous:
            if sites & ~(a | b) == 0:
                partitions[r] = (a & sites, b & sites)
                break
        else:
            split = _search(sites, options, 0, budget)
            if split is None:
                return None, dict(reason='no partition', row=r)
            previous.append(split)
            partitions[r] = split

    # Only one row needs a shared site. First check whether any insertion
    # into an existing partition works. If not, reconsider that partition.
    sparse = sorted(range(N), key=lambda i: rows[i].bit_count())
    for r in sparse:
        a, b = partitions[r]
        valid = (a & ~_blocked(b, options[1], a)) | (b & ~_blocked(a, options[0], b))
        if valid:
            anchor = valid & -valid
            partitions[r] = a | anchor, b | anchor
            return partitions, dict(reason='shared site', row=r)
    for r in sparse:
        for i in _bits(rows[r]):
            split = _search(rows[r], options, 1 << i, budget)
            if split is not None:
                partitions[r] = split
                return partitions, dict(reason='new partition', row=r)
    return None, dict(reason='no shared site', row=None)


def _lock(panels):
    for _, x in panels:
        x.setflags(write=False)
    return tuple(panels)


def fallback(q):
    """Two stripes of command 0, then one isolated measurement of command 1."""
    split = coloring._split(q.dest[0], q.sites)
    if split is None:
        raise ValueError('Expected horizontal offsets admitting stripes')
    halves, _ = split
    return _lock([(0, coloring._board(s)) for s in halves if len(s)]+[(1, coloring._board(q.sites[:1]))])


def design(q, *, limit=LIMIT):
    """Use only measured geometry. Plan all boards before any answer."""
    shifts = tuple(tuple(d[1] for d in pair) for pair in q.info['shifts'])
    rows = [0]*N
    for site in q.sites.tolist():
        r, j = divmod(site, N)
        rows[r] |= 1 << j
    budget = [limit]
    try:
        partitions, proof = _assign(rows, shifts, budget)
    except TimeoutError:
        partitions, proof = None, dict(reason='node cap', row=None)
    if partitions is None:
        panels = fallback(q)
    else:
        panels = _lock([(b, coloring._board([r*N+i for r, pair in enumerate(partitions)
                                             for i in _bits(pair[b])])) for b in (0, 1)])
    ranks = [parity.eliminate(parity.equations(q.dest[b], x))[0] for b, x in panels]
    counts = [int(x.sum()) for _, x in panels]
    placed = sum(x for _, x in panels).ravel()
    if (ranks != counts or sum(counts) != len(q.sites)+1 or
            not np.array_equal(np.flatnonzero(placed), q.sites) or (placed == 2).sum() != 1):
        raise ValueError('Cannot certify all readings')
    return panels, dict(**proof, anchor=int(np.argmax(placed)), nodes=limit-budget[0],
                        ranks=ranks, min_boards=(None if proof['reason'] == 'node cap'
                                                 and len(panels) > 2 else len(panels)))


def shuffle(panels, rng):
    """Keep anchor, commands, placement set and individual board sizes."""
    x = sum(x for _, x in panels).ravel()
    anchor, = np.flatnonzero(x == 2)
    pool = rng.permutation(np.flatnonzero(x == 1))
    shuffled = []
    for b, board in panels:
        repeated = bool(board.flat[anchor])
        n = int(board.sum())-int(repeated)
        sites, pool = pool[:n], pool[n:]
        shuffled.append((b, coloring._board(np.append(sites, anchor) if repeated else sites)))
    if len(pool):
        raise ValueError('Inconsistent board counts')
    return _lock(shuffled)
