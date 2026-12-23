"""Score selective answers, delays and changes to the initial prediction."""
import numpy as np


def score(truth, first, answer, when, returning, steps=24):
    """Include every episode. A pending case waits the full observation window.

    Decisions and successes are counts at each tick, including tick zero.
    Cases left open receive neither credit for a hit nor a penalty for a miss.
    """
    if (isinstance(steps, bool) or not isinstance(steps, (int, np.integer))
            or steps < 0):
        raise ValueError('Expected a nonnegative integer observation window')
    steps = int(steps)
    vectors = [np.asarray(v) for v in (truth, first, answer, when, returning)]
    if any(v.ndim != 1 or v.shape != vectors[0].shape for v in vectors):
        raise ValueError('Expected equal-length vectors')
    truth, first, answer, when, returning = vectors
    if returning.dtype.kind != 'b':
        raise ValueError('Expected a Boolean return indicator')
    for v, low, high in ((truth,0,7), (first,0,7), (answer,-1,7), (when,-1,steps)):
        if v.dtype.kind not in 'iu' or (v < low).any() or (v > high).any():
            raise ValueError('Invalid state or decision tick')
    pending = when == -1
    if not np.array_equal(pending, answer == -1):
        raise ValueError('Pending state and tick must both be -1')

    when = when.astype(np.int64)
    initial = when == 0
    delayed = when > 0
    prior = first == truth
    right = answer == truth
    wrong = ~pending & ~right
    waits = np.where(pending,steps,when)

    def counts(rows):
        def count(mask):
            return int(np.count_nonzero(mask & rows))

        def histogram(mask):
            return np.bincount(when[rows & mask], minlength=steps+1).tolist()

        return dict(n=int(rows.sum()), first_correct=count(prior),
                    initial_answered=count(initial), initial_correct=count(initial & right),
                    deferred=count(~initial), deferred_first_right=count(~initial & prior),
                    delayed_answered=count(delayed), delayed_correct=count(delayed & right),
                    pending=count(pending), pending_first_right=count(pending & prior),
                    correct=count(right), wrong=count(wrong), caught=count(~prior & right),
                    overturned=count(prior & wrong), delay_ticks=int(waits[rows].sum()),
                    decisions=histogram(~pending), successes=histogram(right))

    return dict(total=counts(np.ones_like(returning)),
                returning=counts(returning), echo=counts(~returning))


def merge(total, row):
    """Add a score to total in place without aliasing the input histograms."""
    if total and (total.keys() != row.keys() or any(
            total[g].keys() != vals.keys() or
            any(len(total[g][k]) != len(vals[k]) for k in ('decisions','successes'))
            for g,vals in row.items())):
        raise ValueError('Score fields and observation windows must match')
    for group, values in row.items():
        dest = total.setdefault(group,{})
        for name, value in values.items():
            if isinstance(value,list):
                previous = dest.get(name,[0]*len(value))
                dest[name] = [a+b for a,b in zip(previous,value,strict=True)]
            else:
                dest[name] = dest.get(name,0) + value
    return total
