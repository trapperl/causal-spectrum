"""Optional extra search for 4–32 step goals. Keep the original plan on ties.

Rank short beginnings and endings with the same sampled continuations and
histories. For one pair at a time, evaluate every middle word. All execution
uses the graph 110 transition or its packed binary specialization.
"""
import numpy as np

import spectrum_plan as base
import world126

SAMPLES = 32
SAMPLE_SEED = 32178


def _pack(board):
    """Store one 24-cell row in the low bits of an unsigned 32-bit word."""
    b = np.packbits(board, axis=-1, bitorder='little').astype(np.uint32)
    return b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16)


def _step(x, plus, vertical):
    """Packed graph 110 as in spread133, with cheap scalar-axis batches."""
    def shift(z, forward):
        def rows():
            return np.roll(z, 1 if forward else -1, axis=-1)

        def columns():
            if forward:
                return ((z << 1) & 0xffffff) | (z >> 23)
            return (z >> 1) | ((z & 1) << 23)

        if np.ndim(vertical) == 0:
            return rows() if vertical else columns()
        return np.where(vertical, rows(), columns())

    a, b = shift(x & plus, True), shift(x & ~plus, False)
    blocked = x | (a & b)
    stays = (plus & shift(blocked, False)) | (~plus & shift(blocked, True))
    return (x & stays) | (~x & (a ^ b))


def _loss(ends, goal):
    """Smoothed probability of each goal bit across 32 imagined futures."""
    packed = np.ascontiguousarray(ends ^ goal, dtype='<u4')
    miss = np.unpackbits(packed.view('u1').reshape(*ends.shape, 4),
                         axis=-1, bitorder='little')[..., :24]
    hits = SAMPLES-miss.sum(axis=1, dtype=np.int64)
    q = (2*hits+1)*base.Q//(2*SAMPLES+2)
    return base._COST[q].sum((1, 2))


def _rank(plus, start, goal, steps):
    k = steps//4
    words = (np.arange(1 << k)[:, None] >> np.arange(k-1, -1, -1)) & 1
    draws = np.random.default_rng(SAMPLE_SEED).integers(2, size=(steps-k, SAMPLES),
                                                      dtype=np.int64)

    def run(x, bits):
        for b in bits:
            x = _step(x, plus[b], b[..., None])
        return x

    # Axes: candidate word, imagined future, packed board rows. Reuse the
    # same sampled histories for all endings instead of simulating them again.
    starts = run(start, words.T[..., None])
    first = _loss(run(starts, draws), goal)
    histories = run(start, draws)
    last = _loss(run(histories, words.T[..., None]), goal)
    pairs = np.argsort((first[:, None]+last).ravel(), stable=True)
    work = len(words)*k + len(words)*SAMPLES*steps + SAMPLES*(steps-k)
    return words, starts[:, 0], pairs, work


def _connect(plus, start, goal, middle, suffix):
    """The j-th row follows the middle word given by the binary digits of j."""
    states = start[None]
    for _ in range(middle):
        children = [_step(states, plus[b], b) for b in (0, 1)]
        states = np.stack(children, axis=1).reshape(-1, 24)
    for b in suffix:
        states = _step(states, plus[b], b)
    distances = np.bitwise_count(states ^ goal).sum(axis=-1)
    j = int(distances.argmin())
    bits = tuple((j >> bit) & 1 for bit in reversed(range(middle)))
    return bits, states[j], int(distances[j]), 2*(len(states)-1)+len(states)*len(suffix)


def search(links, start, goal, steps, width=16, retries=1):
    """Yield the original beam result, then the incumbent after each extra pair.

    Stop on exact goal or exhaustion. Expanded counts all graph updates, including
    sampling and replay. The initial beam also performs approximate projections.
    Ranking is heuristic. Confidence in a plan depends on the supplied map.
    """
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer))
           for v in (steps, retries)) or not 4 <= steps <= 32 or not 0 <= retries <= 64:
        raise ValueError('Expected 4–32 steps and 0–64 retries')
    steps, retries = int(steps), int(retries)
    links, start, goal = (np.array(v, copy=True) for v in (links, start, goal))
    best = base.plan(links, start, goal, steps, width)
    yield best
    if best.exact or retries == 0:
        return
    plus = _pack(np.moveaxis(links, -1, 0))
    target = _pack(goal)
    words, starts, order, work = _rank(plus, _pack(start), target, steps)
    middle = steps-2*words.shape[1]
    work += best.expanded
    for pair in order[:retries]:
        i, j = divmod(int(pair), len(words))
        inner, packed, distance, moves = _connect(plus, starts[i], target, middle, words[j])
        work += moves
        if distance < best.distance:
            commands = tuple(map(int, words[i])) + inner + tuple(map(int, words[j]))
            board = start[None].astype('u1')
            for b in commands:
                board = world126.predict(board, links, b)
            work += steps
            end = board[0].astype(bool)
            if not np.array_equal(_pack(end), packed) or np.count_nonzero(end != goal) != distance:
                raise ValueError('Packed candidate failed graph replay')
            end.setflags(write=False)
            best = base.Plan(commands, end, distance == 0, work, distance)
        else:
            best = base.Plan(best.commands, best.end, best.exact, work, best.distance)
        yield best
        if best.exact:
            return
