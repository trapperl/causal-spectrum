"""123. Compare the two sides of a beam cutoff using only ordinal features."""
from fractions import Fraction

import numpy as np

NAMES = ('bias', 'early', 'late', 'long', 'siblings', 'parent', 'square',
         'floor', 'extreme', 'surprise', 'variance', 'current', 'spread',
         'edge', 'compatible', 'diversity')
RIDGE = 256
SCALE = 256
CELLS = 48*48


def disputed(step, left):
    return 4 <= step <= 19 and left > 0


def bonus(order):
    """Subtract eight ranks from the bottom half. Break ties in log order."""
    if len(order) != 16:
        raise ValueError('Expected a full cutoff')
    return np.asarray(order).reshape(2, 8).T.ravel()


def features(step, left, values, parent_ranks):
    """Candidates in ascending word order. Cast all gate inputs to Python ints.

    Only comparisons use the existing floating losses. The gate has no access
    to the requested word, the world ID or any environment transition.
    """
    order = np.argsort(values[:, 0], kind='stable')
    out, add = order[4:8], order[8:12]
    # In ascending word order the two children of a parent are neighbors.
    top = set(order[:4]//2)
    def relatives(ids):
        return sum(i//2 in top for i in ids)

    def advantage(col):
        # Pairwise wins minus losses over four removals x four replacements.
        a, b = col[out, None], col[add]
        return int((a > b).sum()) - int((a < b).sum())

    def diversity(ids):
        return len(top | set(ids//2))

    return (8, 8*int(step <= 8), 8*int(step >= 13), 8*int(left >= 16),
            2*(relatives(add)-relatives(out)), advantage(parent_ranks),
            *(advantage(values[:, j]) for j in range(1, 7)),
            4*(len(set(order[:8]//2))-6),
            2*(int(parent_ranks[order[7]])-int(parent_ranks[order[8]])),
            2*(int((parent_ranks[add] < 4).sum())-int((parent_ranks[out] < 4).sum())),
            4*(diversity(add)-diversity(out)))


def reward(original, changed):
    """One extra exact hit outweighs any change in board error."""
    if not (0 <= original <= CELLS and 0 <= changed <= CELLS):
        raise ValueError('Invalid endpoint errors')
    return 2*CELLS*((changed == 0)-(original == 0)) + original-changed


def fit(rows):
    """Exact ridge normal equations. Quantize once, ties to even."""
    p = len(NAMES)
    a = [[RIDGE*int(i == j) for j in range(p+1)] for i in range(p)]
    for x, y in rows:
        if len(x) != p or any(type(k) is not int or abs(k) > 16 for k in x):
            raise ValueError('Expected bounded integer features')
        for i, v in enumerate(x):
            for j, w in enumerate(x):
                a[i][j] += v*w
            a[i][-1] += v*y
    # The ridge makes every leading principal minor positive.
    for i in range(p):
        pivot = a[i][i]
        a[i] = [Fraction(v, pivot) for v in a[i]]
        for j in range(p):
            if j != i:
                factor = a[j][i]
                a[j] = [v-factor*w for v, w in zip(a[j], a[i], strict=True)]
    return [round(row[-1]*SCALE) for row in a]


def value(weights, x):
    return sum(a*b for a, b in zip(weights, x, strict=True))


def schedule(rows, weights, depth):
    """Approximate stopping values using the pooled score distribution per step."""
    future, cutoffs = 0, []
    for step in reversed(range(4, min(depth, 20))):
        cutoffs.append(future)
        offers = [value(weights, row[-1]) for row in rows if row[2] == step]
        if not offers:
            raise ValueError('Missing training step')
        future = round(Fraction(sum(max(v, future) for v in offers), len(offers)))
    return cutoffs[::-1]
