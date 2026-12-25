"""Target-guided width-48 retry on Boolean boards, with 64 bit-parallel futures.

Only the closed-set and inverse tests prove impossibility. Sampling and the
spatial penalty rank the survivors. A missed goal can still be reachable.
"""
from itertools import product

import numpy as np

from spectrum_cuts import Cuts
from spectrum_endings import endings
import spectrum_plan as base
import world126

WIDTH = 48
LANES = 64
TAIL = 6
FULL = np.uint64((1 << LANES)-1)
# Half a count of smoothing on either outcome, then fixed-point log loss.
LOSS = base._COST[(2*np.arange(LANES+1)+1)*base.Q//(2*LANES+2)]


def _rank_endings(links, start, goal, steps, choices):
    """Project to the start of the ending, then condition on known commands."""
    flow = base._Flow(links)
    n = len(choices[0])
    prior = flow.project(start[None], steps-n)[0]
    q, cells = base.Q, base.CELLS
    mass = np.zeros(cells+1, dtype=np.int64)
    x = mass[:cells]
    flux = np.zeros(2*cells+1, dtype=np.int64)

    def cost(word):
        x[:] = prior
        for b in word:
            send = flux[b*cells:(b+1)*cells]
            # No factor of 1/2 here. This command is fixed. Each incoming
            # list reads only the current axis and the zero sentinel.
            send[:] = x*(q-mass[flow.dest[b]])*(q-mass[flow.rival[b]]) >> (2*base.BITS)
            a, c = flow.incoming[2*b:2*b+2]
            x[:] += flux[a]+flux[c]-send
        return base._COST[np.where(goal.ravel(), x, q-x)].sum()

    return sorted(choices, key=cost)


def _words(remaining, choices):
    """Return one command per row, each bit indexing a continuation.

    For the unknown middle, each row is a distinct nonzero linear form on
    six binary coordinates. Every pair of actions has all four combinations
    equally often. The high bit makes the second half complementary. The
    fixed permutation depends only on length, never on the challenge seed.
    """
    free = remaining-len(choices[0])
    if len(choices) << free <= LANES:
        all_words = [p+s for p in product((0, 1), repeat=free) for s in choices]
        words = np.asarray([all_words[i % len(all_words)] for i in range(LANES)])
        complete = True
    else:
        indices = np.arange(LANES)
        forms = np.random.default_rng([328, free]).permutation(32)[:free]+32
        middle = np.bitwise_count(indices[:, None] & forms) & 1
        order = np.random.default_rng([328, remaining]).permutation(LANES)
        last = np.asarray(choices)[order % min(4, len(choices))]
        words = np.column_stack((middle, last))
        complete = False
    packed = np.packbits(words.T, axis=1, bitorder='little').copy()
    return packed.view('<u8').ravel(), complete


class _Futures:
    """One uint64 per cell and path prefix. Bits do not interact across lanes."""

    def __init__(self, links):
        self.indices = []
        ids = np.arange(base.CELLS).reshape(24, 24)
        for b in (0, 1):
            plus = links[..., b]
            left, right = (np.roll(ids, d, axis=1-b) for d in (1, -1))
            a = np.where(plus.ravel()[left], left, base.CELLS)
            c = np.where(~plus.ravel()[right], right, base.CELLS)
            dest = np.where(plus, right, left)
            self.indices.append((a.ravel(), c.ravel(), dest.ravel()))

    def run(self, boards, commands):
        cells = base.CELLS
        data = np.zeros((cells+1, len(boards)), dtype=np.uint64)
        x = data[:cells]
        x[:] = np.uint64(0)-boards.reshape(-1, cells).T.astype(np.uint64)

        def axis(b):
            a, c, dest = self.indices[b]
            u, v = data[a], data[c]
            # Occupied sources stay for an occupied or contested destination.
            # Empty sites fill if exactly one source proposes.
            return (x | (u & v))[dest], u ^ v

        for mask in commands:
            if mask.ndim == 0 and (mask == 0 or mask == FULL):
                stay, enter = axis(int(mask != 0))
            else:
                stay0, enter0 = axis(0)
                stay1, enter1 = axis(1)
                stay = (stay0 & ~mask) | (stay1 & mask)
                enter = (enter0 & ~mask) | (enter1 & mask)
            x[:] = (x & stay) | (~x & enter)
        return x


def _score(outcomes, goal):
    """Combine log loss with local count errors at two spatial scales."""
    hits = np.bitwise_count(outcomes.T).astype(np.int64)
    log = LOSS[np.where(goal.ravel(), hits, LANES-hits)].sum(1)

    def smooth(x):
        return 4*x+sum(np.roll(x, d, axis=a) for a in (1, 2) for d in (1, -1))

    err = (hits*(base.Q//LANES)-goal.ravel()*base.Q).reshape(-1, 24, 24)
    near = smooth(err)
    far = smooth(near)
    # |err| <= 2^12, |near| <= 2^15, |far| <= 2^18. Sum below 2^47.
    local = (32*(near*near).sum((1, 2))+(far*far).sum((1, 2))) >> 29
    return log+local


def _closest(outcomes, goal):
    mismatch = np.where(goal.reshape(-1, 1), ~outcomes, outcomes)
    raw = np.ascontiguousarray(mismatch, dtype='<u8').view('u1')
    distances = np.unpackbits(raw, axis=1, bitorder='little').sum(0, dtype=np.uint16)
    i = int(distances.argmin())
    return i//LANES, i % LANES, int(distances[i])


def _edits(actions):
    """Try Hamming neighbors, block edits and shifts at fixed horizon."""
    n = len(actions)
    for i in range(n):
        for j in range(i, n):
            word = list(actions)
            word[i] ^= 1
            if i != j:
                word[j] ^= 1
            yield tuple(word)
    for size in (1, 2, 3, 4):
        for i in range(n-size+1):
            shorter = actions[:i]+actions[i+size:]
            for j in range(n-size+1):
                for block in product((0, 1), repeat=size):
                    yield shorter[:j]+block+shorter[j:]
        if size == 1:
            # Try a local replacement before more costly multi-move shifts.
            for i in range(n-5):
                for block in product((0, 1), repeat=6):
                    yield actions[:i]+block+actions[i+6:]


def _repair(futures, start, goal, suffixes, actions, distance, allowance):
    """Spend spare ranking updates on exact edits. Stop at a local minimum."""
    n = len(actions)
    depth = len(suffixes[0])
    allowed = set(suffixes)
    work = 0
    while distance and work+n <= allowance:
        limit = LANES*((allowance-work)//n)
        unique = {}
        for word in _edits(actions):
            if word != actions and word[-depth:] in allowed:
                unique[word] = None
                if len(unique) == limit:
                    break
        if not unique:
            break
        words = list(unique)
        batches = (len(words)+LANES-1)//LANES
        words.extend([words[0]]*(batches*LANES-len(words)))
        packed = np.packbits(np.asarray(words, dtype='u1').T, axis=1, bitorder='little')
        masks = packed.copy().view('<u8')
        states = futures.run(np.broadcast_to(start, (batches, 24, 24)), masks)
        work += batches*n
        i, lane, errors = _closest(states, goal)
        if errors >= distance:
            break
        distance, actions = errors, words[LANES*i+lane]
    return actions, distance, work


def retry(links, start, goal, first, *, width=WIDTH, ranker=None):
    """Return the best plan and retry work only. Lower ranker costs win.

    Without a ranker this is the original fixed-point planner. An optional
    competitor sees only the same sampled futures, target and remaining depth.
    """
    if width not in (24, WIDTH) or type(width) is not int:
        raise ValueError('Expected a width of 24 or 48')
    steps = len(first.commands)
    if not 1 <= steps <= 32:
        raise ValueError('Expected 1–32 commands')
    stats = dict(graph=0, projected=0, packed=0, cuts=0, endings=0)
    if first.exact:
        return first, stats
    depth = min(TAIL, steps)
    suffixes = endings(links, goal, depth)
    stats['endings'] = len(suffixes)
    if not suffixes:
        return first, stats
    if len(suffixes) << (steps-depth) > LANES:
        suffixes = _rank_endings(links, start, goal, steps, suffixes)
        stats['projected'] = steps-depth+len(suffixes)*depth

    screen, futures = Cuts(links, goal), _Futures(links)
    commands, distance = first.commands, first.distance
    paths = [()]
    boards = start[None].astype('u1')
    history = np.zeros(1, dtype=np.int64)
    for remaining in range(steps, depth-1, -1):
        if remaining < steps:
            boards = np.concatenate([world126.predict(boards, links, b) for b in (0, 1)])
            stats['graph'] += len(boards)
            paths = [prefix+(b,) for b in (0, 1) for prefix in paths]
            history = np.tile(history, 2)

        live = screen.live(boards)
        stats['cuts'] += int((~live).sum())
        boards, history = boards[live], history[live]
        paths = [paths[i] for i in np.flatnonzero(live)]
        if not paths:
            break
        if len(paths) <= width and len(suffixes) << (remaining-depth) > LANES:
            continue

        sampled, complete = _words(remaining, suffixes)
        outcomes = futures.run(boards, sampled)
        stats['packed'] += remaining*len(paths)
        i, lane, errors = _closest(outcomes, goal)
        if errors < distance:
            commands = paths[i]+tuple((int(mask) >> lane) & 1 for mask in sampled)
            distance = errors
        if distance == 0 or complete:
            break
        costs = _score(outcomes, goal) if ranker is None else ranker(outcomes, goal, remaining)
        score = costs+(5*history)//8
        keep = np.argsort(score, stable=True)[:width]
        history = score[keep]-score[keep[0]]
        paths = [paths[i] for i in keep]
        boards = boards[keep]

    if steps > TAIL and paths and distance:
        # A reset in the decision policy trades away half the search width.
        # At width 24 the first ranking is one level earlier (32 candidates).
        allowance = 32864 if width == WIDTH else 17920
        spare = allowance-stats['packed']-stats['projected']
        stats['before_repair'] = distance
        commands, distance, extra = _repair(futures, start, goal, suffixes,
                                            commands, distance, spare)
        stats['repair'] = extra
        stats['packed'] += extra

    end = first.end
    if distance < first.distance:
        # Recheck any replacement independently with the ordinary prediction graph.
        state = start[None].astype('u1')
        for b in commands:
            state = world126.predict(state, links, b)
        stats['graph'] += steps
        end = state[0].astype(bool)
        if int((end != goal).sum()) != distance:
            raise ValueError('Bit-parallel prediction disagreed with graph replay')
        end.setflags(write=False)

    expanded = first.expanded+stats['graph']+LANES*stats['packed']
    return base.Plan(commands, end, distance == 0, expanded, distance), stats
