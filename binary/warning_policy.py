"""Route one query per round, using learned rules on the six latest bits."""
from operator import index

import numpy as np

from revisit_policy import DELAY, WARM


WINDOW = 144


def _compile(plans, worlds):
    """Share repeated predicates across plans, evaluating only their active rows."""
    groups = {}
    for i, (rules, hold) in enumerate(plans):
        if index(hold) < 0:
            raise ValueError('Expected a nonnegative hold')
        for rule in rules:
            keys = tuple(map(index, rule['keys']))
            table, length, misses = (index(rule[k]) for k in ('table', 'length', 'misses'))
            if (not keys or len(set(keys)) != len(keys) or min(keys) < 0 or max(keys) > 5
                    or not 0 <= table < 1 << (1 << len(keys))
                    or not 0 <= misses < length):
                raise ValueError('Invalid warning rule')
            groups.setdefault((keys, table, length, misses), set()).add(i)
    result = []
    for (keys, table, length, misses), indices in groups.items():
        if max(indices) - min(indices) + 1 == len(indices):
            rows = slice(min(indices)*worlds, (max(indices)+1)*worlds)
        else:
            rows = (np.array(sorted(indices))[:, None]*worlds + np.arange(worlds)).ravel()
        # Bit k stores the input named by k. Use the listed key order to
        # extract the table row, most significant selected bit first.
        lookup = np.empty(64, dtype=np.int8)
        for code in range(64):
            row = 0
            for k in keys:
                row = 2*row + ((code >> k) & 1)
            lookup[code] = (table >> row) & 1
        totals = np.zeros(len(indices)*worlds, dtype=np.int32)
        result.append((rows, lookup, length, length-misses, length+max(keys)//2, totals))
    return result


def _pick(hits, counts, blocked):
    """Maximize (hits + 3)/(count + 4), breaking ties by the first ID."""
    den = counts + 4
    # A uniform penalty larger than the full score range restores the usual
    # ranking if all three sources are temporarily excluded.
    num = hits + 3 - 2*den*blocked
    first = (num[:, 1]*den[:, 0] > num[:, 0]*den[:, 1]).astype(np.intp)
    i = np.arange(len(first))
    return np.where(num[:, 2]*den[i, first] > num[i, first]*den[:, 2], 2, first)


def run(primary, feedback, ask, plans):
    """Return chosen devices, requested bits and alerts as [plan, world, step].

    Each (rules, hold) plan can sideline a source only after reading it.
    The first 96 rounds sample cyclically. Later decisions use only feedback
    released at least 16 rounds after the original report.
    """
    worlds, steps = primary.shape
    if not plans or feedback.shape != primary.shape or not worlds or not steps:
        raise ValueError('Expected plans and matching nonempty panels')
    compiled = _compile(plans, worlds)
    holds = np.repeat(np.array([k for _, k in plans], dtype=np.int64), worlds)
    w = np.tile(np.arange(worlds), len(plans))
    ix = np.arange(len(w))
    hits = np.zeros((len(w), 3), dtype=np.int32)
    counts = np.zeros_like(hits)
    until = np.zeros_like(hits, dtype=np.int64)
    streak = np.zeros(len(w), dtype=np.int32)
    chosen = np.empty((steps, len(w)), dtype=np.int8)
    bits = np.empty_like(chosen)
    codes = np.empty_like(chosen, dtype=np.uint8)
    alerted = np.zeros_like(chosen, dtype=bool)
    for t in range(steps):
        due = t - DELAY
        if due >= 0:
            src = chosen[due]
            counts[ix, src] += 1
            hits[ix, src] += bits[due] == feedback[w, due]
            old = due - WINDOW
            if old >= 0:
                src = chosen[old]
                counts[ix, src] -= 1
                hits[ix, src] -= bits[old] == feedback[w, old]
        if t < WARM:
            pick = np.full(len(w), t % 3, dtype=np.intp)
        else:
            pick = _pick(hits, counts, until > t)
        chosen[t] = pick
        bits[t] = ask(t, w, pick)
        if t:
            streak *= chosen[t-1] == pick
        streak += 1
        previous = codes[t-1] if t else 0
        codes[t] = ((previous << 2) & 63) | (bits[t] << 1) | primary[w, t]
        for rows, lookup, length, threshold, required, totals in compiled:
            totals += lookup[codes[t, rows]]
            if t >= length:
                totals -= lookup[codes[t-length, rows]]
            if t >= WARM:
                alerted[t, rows] |= (streak[rows] >= required) & (totals >= threshold)
        trigger = ix[alerted[t]]
        until[trigger, pick[trigger]] = t + 1 + holds[trigger]
    shape = (len(plans), worlds, steps)
    return tuple(a.T.reshape(shape) for a in (chosen, bits, alerted))
