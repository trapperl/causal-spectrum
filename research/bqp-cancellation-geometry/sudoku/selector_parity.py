"""Parity of selector boxes, linked-selector reduction, shared proof fitting.

Run from research/bqp-cancellation-geometry as a sudoku module. All linear
algebra is binary. A None returned by product_probe is inconclusive.
"""
from .rank_selection import affine, basis, parity, solve

LEFT, RIGHT, BOTH = range(3)


def product_probe(core, modes):
    """Return the unique core word on odd parity and None on even parity."""
    if len(modes) != len(core.rows):
        raise ValueError("one mode per check")
    rows = []
    for pair, mode in zip(core.rows, modes):
        if mode in (LEFT, RIGHT):
            rows.append(pair[mode])
        elif mode == BOTH:
            (a, b), (c, d) = pair
            rows.append((a ^ c, 1 ^ b ^ d))
        else:
            raise ValueError("bad mode")
    if len(basis(dict(enumerate(rows)))) != len(core.columns):
        return None
    return solve(rows)


def coefficient(core, mask):
    if not 0 <= mask < 1 << len(core.rows):
        raise ValueError("bad monomial mask")
    modes = [BOTH if mask >> i & 1 else LEFT for i in range(len(core.rows))]
    return int(product_probe(core, modes) is not None)


def recover(core, modes):
    """Return a selector and lifted original witness on an odd box."""
    modes = list(modes)
    word = product_probe(core, modes)
    if word is None:
        return None
    # A BOTH equation makes exactly one factor vanish at this word.
    for i, mode in enumerate(modes):
        if mode == BOTH:
            a, b = core.rows[i][0]
            modes[i] = parity(a, word) ^ b
    # The resulting selection is consistent, but need not have full rank.
    return sum(v << i for i, v in enumerate(modes)), core.lift(word)


def linked_formula(nvars, clauses):
    """Return dimension, factors, left pins, and (i,j,xor) links for 3-CNF."""
    clauses = [tuple(clause) for clause in clauses]
    if nvars < 0 or any(len(c) != 3 or any(not 1 <= abs(l) <= nvars for l in c)
                        for c in clauses):
        raise ValueError("expected signed 1-based literals in triples")
    counts = [0] * nvars
    for clause in clauses:
        for lit in clause:
            counts[abs(lit)-1] += 1
    factors, pins, links = [], [], []
    n = 0

    def cycle(k, copy):
        nonlocal n
        start = len(factors)
        z = [1 << (n+i) for i in range(k)]
        t = 1 << (n+k)
        n += k+1
        for i, v in enumerate(z):
            nxt = z[(i+1) % k]
            factors.append((affine(v, 0), affine(nxt if copy else v ^ nxt, 0)))
        for v in z[:2]:
            pins.append(len(factors))
            factors.append((affine(t, 0), affine(t ^ v, 0)))
        return iter(range(start, start+k))

    slots = [cycle(max(3, k), True) for k in counts]
    for clause in clauses:
        for i, lit in zip(cycle(3, False), clause):
            j = next(slots[abs(lit)-1])
            links.append((i, j, int(lit > 0)))
    return n, factors, pins, links


def advance(state, transition):
    """Transition stored by rows. State and output are bitmasks."""
    out = 0
    while state:
        bit = (state & -state).bit_length()-1
        out ^= transition[bit]
        state ^= 1 << bit
    return out


def fit_contradiction(core, start, layers):
    """Find output masks w_i for a supplied binary linear state machine.

    Each layer is (transition0, transition1) with one output mask per
    input coordinate. State width is fixed (pad layers with zeroes).
    A returned tuple certifies impossibility. None is inconclusive.
    """
    c = len(core.rows)
    if len(layers) != c:
        raise ValueError("one layer per selector")
    if not c:
        return None
    width = len(layers[0][0])
    if (not 0 <= start < 1 << width or
            any(len(layer) != 2 or any(len(mat) != width or any(
                not 0 <= a < 1 << width for a in mat) for mat in layer)
                for layer in layers)):
        raise ValueError("bad machine dimensions")
    # Lift a state to copies multiplied by each selected row bit plus
    # a constant. Process one column of the augmented matrix at a time.
    h = len(core.columns)
    unit = (1 << width)-1
    equations = []
    for col in range(h+1):
        reachable = [((start,) + (0,)*c, 1)]
        for i, (pair, layer) in enumerate(zip(core.rows, layers)):
            pivots = {}
            for blocks, const in reachable:
                for (a, b), mat in zip(pair, layer):
                    out = [advance(v, mat) for v in blocks]
                    if (b if col == h else (a >> col) & 1):
                        out[i+1] = out[0]
                    vec = const
                    for block in reversed(out):
                        vec = (vec << width) | block
                    while vec:
                        key = vec.bit_length()-1
                        if key not in pivots:
                            pivots[key] = vec
                            break
                        vec ^= pivots[key]
            reachable = [(tuple((v >> (j*width)) & unit for j in range(c+1)),
                          v >> ((c+1)*width)) for v in pivots.values()]
        for blocks, const in reachable:
            row = sum(block << (i*width) for i, block in enumerate(blocks[1:]))
            equations.append((row, const if col == h else 0))
    packed = solve(equations)
    if packed is None:
        return None
    return tuple((packed >> (i*width)) & unit for i in range(c))
