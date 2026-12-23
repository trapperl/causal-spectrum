"""Find Boolean events whose recent occurrence predicts delayed mistakes."""
from fractions import Fraction
from heapq import heappush, heapreplace
from itertools import combinations

import numpy as np

from logic_rules import masks, partition
from revisit_policy import DELAY, WARM

FEATURES = 6
LENGTHS = (8, 12, 16, 20)
HISTORY = max(LENGTHS) + FEATURES//2 - 1
HORIZON = 4
MIN_HITS = 64
SHORTLIST = 512
MAX_RULES = 6


def tables(k):
    """All truth tables depending on every listed variable, without duplicates."""
    for g in range(1, (1 << (1 << k)) - 1):
        if all(any(((g >> i) ^ (g >> (i ^ (1 << j)))) & 1
                   for i in range(1 << k)) for j in range(k)):
            yield g


def contexts(primary, chosen, bits, check):
    """Build anonymous signal columns and future-error targets for training.

    Only consider positions with the same device throughout the longest
    history and the next four predictions. All four checks must have arrived
    before this training stream ends. Index zero is the oldest packed bit.
    """
    if not primary.shape == chosen.shape == bits.shape == check.shape or bits.ndim != 2:
        raise ValueError('Expected aligned, two-dimensional streams')
    steps = bits.shape[1]
    rows = bits.size
    flat = lambda x: x.reshape(rows, 1)
    # Right shifting aligns older observations with the current round.
    all_rows, x, y = masks(np.column_stack((np.ones(rows, np.uint8), flat(primary), flat(bits))))
    cols = [v >> k for k in range(FEATURES//2) for v in (x, y)]
    same = np.zeros_like(chosen, dtype=np.int8)
    same[:, 1:] = chosen[:, 1:] == chosen[:, :-1]
    until = steps-DELAY-HORIZON
    first = WARM + HISTORY - 1
    if until <= first:
        raise ValueError('Streams too short to supply delayed feedback')
    eligible = np.zeros_like(same)
    # Cumulative count of switches strictly after the first included row.
    breaks = (1-same).cumsum(1)
    t = np.arange(first, until)
    eligible[:, t] = breaks[:, t+HORIZON] == breaks[:, t-HISTORY+1]
    failures = (bits != check).cumsum(1)
    bad = np.zeros_like(same)
    bad[:, t] = failures[:, t+HORIZON] - failures[:, t] >= 2
    valid, bad_rows = masks(np.column_stack((flat(eligible), flat(bad))))
    return all_rows, cols, valid, bad_rows & valid


def windows(flags, valid, universe):
    """Consecutive occurrences or all but one. One bit per possible end time."""
    exact = almost = universe
    for length in range(1, max(LENGTHS)+1):
        shifted = flags >> (length-1)
        almost = exact | (almost & shifted)
        exact &= shifted
        if length in LENGTHS:
            yield length, 0, exact & valid
            yield length, 1, almost & valid


def strength(event, bad, n, errors):
    """Rank positive excess of future errors using exact integer cross-products."""
    count = event.bit_count()
    if count < MIN_HITS or count >= n:
        return None
    hits = (event & bad).bit_count()
    excess = n*hits - count*errors
    if excess <= 0:
        return None
    # Remaining factors in the 2x2 chi-squared statistic are common to this pass.
    return Fraction(excess**2, count*(n-count)), count, hits


def discover(primary, chosen, bits, check):
    all_rows, cols, valid, bad = contexts(primary, chosen, bits, check)
    n, errors = valid.bit_count(), bad.bit_count()
    retained = []
    programs = candidates = 0
    for arity in (1, 2, 3):
        functions = list(tables(arity))
        for keys in combinations(range(FEATURES), arity):
            cells = partition(all_rows, cols, keys)
            for g in functions:
                programs += 1
                flags = 0
                for i, cell in enumerate(cells):
                    if g & (1 << i):
                        flags |= cell
                for length, misses, event in windows(flags, valid, all_rows):
                    candidates += 1
                    found = strength(event, bad, n, errors)
                    if found is None:
                        continue
                    entry = (found[0], -candidates, keys, g, length, misses, event)
                    if len(retained) < SHORTLIST:
                        heappush(retained, entry)
                    elif entry[:2] > retained[0][:2]:
                        heapreplace(retained, entry)
    # A rule covering the same mistakes as a previous one adds little.
    # Re-rank by prediction of errors in rows still unexplained.
    rules = []
    remaining = valid
    for _ in range(MAX_RULES):
        total = remaining.bit_count()
        err = (remaining & bad).bit_count()
        winner = None
        for _, order, keys, table, length, misses, event in retained:
            found = strength(event & remaining, bad, total, err)
            if found is not None and (winner is None or (found[0], order) > winner[:2]):
                winner = (found[0], order, event, dict(keys=list(keys), table=table,
                    length=length, misses=misses, triggered=found[1], failures=found[2],
                    population=total, background_errors=err))
        if winner is None:
            break
        remaining &= ~winner[2]
        rules.append(winner[3])
    return dict(eligible=n, failures=errors, programs=programs, candidates=candidates,
                shortlist=len(retained), rules=rules)
