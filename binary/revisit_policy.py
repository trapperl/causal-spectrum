"""Online one-reading source selection with delayed binary feedback."""
import numpy as np

DELAY = 16
WARM = 96
RECENT = 12
WINDOWS = (48, 144, 432, 0)  # Zero retains all released feedback.
WEIGHTS = (0, -2, 1, 2, 4)


def _best(hits, counts, matches, seen, weights, blocked=None):
    """Rank fractions by exact integer cross-products. Earlier ID wins a tie."""
    # (hits+3)/(counts+4) - (weight/4)*(matches+1)/(seen+2).
    top = 4*(hits+3)*(seen+2) - weights[:, None]*(matches+1)*(counts+4)
    den = (counts+4)*(seen+2)
    if blocked is not None:
        # A penalty greater than the entire score range. If all sources
        # are blocked, subtracting it from all restores the original ranking.
        top -= 12*den*blocked  # top and den represent four times the score
    a = (top[:, 1]*den[:, 0] > top[:, 0]*den[:, 1]).astype(np.intp)
    ix = np.arange(len(a))
    return np.where(top[:, 2]*den[ix, a] > top[ix, a]*den[:, 2], 2, a)


def run(primary, feedback, ask, plans, delay=DELAY, alerts=None):
    """Evaluate policies in parallel. ask(t, worlds, ids) returns chosen bits.

    Each plan is (feedback window, weight), 'frozen', or 'cycle'. Scoring
    receives neither the current reports nor any unreleased check.
    """
    worlds, steps = primary.shape
    if feedback.shape != primary.shape or not plans or not 0 < delay < WARM:
        raise ValueError('Invalid panels, delay or plans')
    sizes, weights = [], []
    for p in plans:
        if p in ('frozen', 'cycle'):
            sizes.append(0)
            weights.append(0)
        elif p[0] in WINDOWS and p[1] in WEIGHTS:
            sizes.append(p[0])
            weights.append(p[1])
        else:
            raise ValueError('Unknown policy')
    w = np.tile(np.arange(worlds), len(plans))
    weight = np.repeat(np.asarray(weights, dtype=np.int64), worlds)
    size = np.repeat(np.asarray(sizes), worlds)
    cycle = np.repeat([p == 'cycle' for p in plans], worlds)
    frozen = np.repeat([p == 'frozen' for p in plans], worlds)
    ix = np.arange(len(w))
    if alerts is not None:
        if len(alerts) != len(plans) or any(not 1 <= h <= RECENT+1 or k < 0
                                           for h, k in alerts):
            raise ValueError('Invalid alert schedule')
        threshold, hold = np.repeat(np.asarray(alerts), worlds, axis=0).T
        until = np.zeros((len(w), 3), dtype=np.int32)
    expiry = [(k, ix[size == k]) for k in set(sizes) if k]
    hits = np.zeros((len(w), 3), dtype=np.int64)
    counts, matches, seen = (np.zeros_like(hits) for _ in range(3))
    chosen = np.empty((steps, len(w)), dtype=np.int8)
    output = np.empty_like(chosen)

    for t in range(steps):
        due = t-delay
        if due >= 0:
            j = chosen[due]
            counts[ix, j] += 1
            hits[ix, j] += output[due] == feedback[w, due]
            for width, rows in expiry:
                old = due-width
                if old >= 0:
                    j = chosen[old, rows]
                    counts[rows, j] -= 1
                    hits[rows, j] -= output[old, rows] == feedback[w[rows], old]
        if t < WARM:
            pick = np.full(len(w), t % 3, dtype=np.intp)
        else:
            pick = _best(hits, counts, matches, seen, weight,
                         None if alerts is None else until > t)
            pick[cycle] = t % 3
            if t > WARM:
                pick[frozen] = chosen[WARM, frozen]
        chosen[t] = pick
        output[t] = ask(t, w, pick)
        seen[ix, pick] += 1
        matches[ix, pick] += output[t] == primary[w, t]
        if t >= RECENT:
            k = t-RECENT
            j = chosen[k]
            seen[ix, j] -= 1
            matches[ix, j] -= output[k] == primary[w, k]
        if alerts is not None:
            trigger = ix[matches[ix, pick] >= threshold]
            until[trigger, pick[trigger]] = t + 1 + hold[trigger]
    shape = (len(plans), worlds, steps)
    return chosen.T.reshape(shape), output.T.reshape(shape)
