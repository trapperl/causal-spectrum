"""124. Full log trace and a second pass with one optional extra retention step."""
import struct

import numpy as np

import scope_outcomes as prior


base, train = prior.base, prior.train123
SAMPLE = struct.Struct('<HB')


def steps(depth):
    """Reserve a nonterminal decision after the intervention."""
    return range(4, min(20, depth-1))


def protect(log, parent_ranks):
    """Best child of each new parent, then best others, retaining log order.

    Ranks are zero based. The preceding interleave put the new parents at
    positions 1, 3, 5, 7. Both children are eligible, even on a tied loss.
    """
    need = {1, 3, 5, 7}
    take = set()
    for child in log:
        p = int(parent_ranks[child])
        if p in need:
            take.add(child)
            need.remove(p)
    if need:
        raise ValueError('Missing a protected parent')
    for child in log:
        if len(take) == 8:
            break
        take.add(child)
    return np.asarray([j for j in log if j in take]+[j for j in log if j not in take])


def expand(planner, goal, parents, boards, left):
    words, children, ranks = train._expand(planner, parents, boards)
    if left:
        guess = planner.flow.project(children, left)
        q = np.where(goal == 1, guess, 1.-guess)
        loss = -np.log(np.clip(q, 1e-6, 1.)).sum((1, 2))
    else:
        loss = (children != goal).sum((1, 2))
    log = np.argsort(loss, kind='stable')
    return words, children, ranks, loss, log


def sample(loss, log, parents):
    kept = log[:8]
    gap = min(65535, round(16*float(loss[kept[-1]]-loss[kept[0]])))
    return SAMPLE.pack(gap, len(set(parents[kept])))


def decode(buf):
    return [list(pair) for pair in SAMPLE.iter_unpack(buf)]


def search(planner, goal, depth, step=None, extra=False, *, observe=None):
    """One width-eight search. The optional training callback cannot select children."""
    work = prior.beam.cost(prior.beam.widths(depth, False))
    if step is not None and step not in steps(depth):
        raise ValueError('Intervention outside the supported window')
    if step is None and extra:
        raise ValueError('Protection needs a prior change')
    p = base.Plan(0, None, [], work, [], [], [], {})
    parents, boards = np.zeros(1, dtype=np.int64), planner.start[None]
    buf = bytearray()
    for t in range(1, depth+1):
        left = depth-t
        words, children, ranks, loss, log = expand(planner, goal, parents, boards, left)
        order = log
        if step is None and left:
            buf.extend(sample(loss, log, ranks))
            if observe is not None and t in steps(depth):
                alt = prior.gate.bonus(log)[:8]
                observe(t, words[alt], children[alt])
        elif t == step:
            order = prior.gate.bonus(log)
        elif extra and t == step+1:
            order = protect(log, ranks)
        parents, boards = words[order[:8]], children[order[:8]]
        p.orders.append(base._encode(order))
        p.log_orders.append(base._encode(log))
        p.kept.append(parents.tolist())
        p.baseline.append(words[log[:8]].tolist())
    p.word = int(parents[0])
    boards.setflags(write=False)
    p.prediction = boards[0]
    if step is None:
        p.confidence['trace'] = decode(buf)
    else:
        p.confidence['step'] = step
    return p
