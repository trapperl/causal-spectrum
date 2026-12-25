"""136. Integer regression trees for the paired benefit of changing a strategy.

One unit of output is 1/256 of a forecast cell. Each tree corrects the
current residual by an eighth of its mean in each leaf, with even ties.
Only the learned thresholds and integer scores are needed at inference.
"""
import numpy as np


SCALE, ROUNDS, DEPTH, MIN_LEAF = 256, 32, 3, 48
BINS, SHRINK, MAX_ERROR = 16, 8, 9216
MAX_FEATURE = 65535

# R_0 <= 2*9216*256. R_next <= R + ceil(R/8) for the largest absolute
# residual R. After 32 rounds R < (R_0+8)*(9/8)^32 < 2^28. Limiting the
# count to 2^31-1 keeps int64 residual sums below 2^59 in magnitude.
# Larger products for comparing splits use unbounded Python integers.
RESIDUAL_BOUND = 1 << 28
MAX_ROWS = (1 << 31)-1


def _features(x):
    x = np.asarray(x)
    if (x.ndim != 2 or not x.shape[1] or x.dtype.kind not in 'iu'
            or (x.size and (int(x.min()) < 0 or int(x.max()) > MAX_FEATURE))):
        raise ValueError('Expected integer feature columns in 0 through 65535')
    return x.astype(np.int64, copy=False)


def _rounded(value, divisor):
    """Exact nearest-even integer, including negative values."""
    q, r = divmod(int(value), int(divisor))
    return q+int(2*r > divisor or (2*r == divisor and q % 2))


def _cuts(column):
    """Choose feasible cut positions nearest the 15 target ranks j*n/16.

    Equal values always stay together. On equal rank distance, take the
    smaller threshold. Duplicate thresholds collapse to one candidate.
    """
    values, count = np.unique(column, return_counts=True)
    positions = count.cumsum(dtype=np.int64)
    valid = (positions >= MIN_LEAF) & (positions <= len(column)-MIN_LEAF)
    ranks = BINS*positions[valid]
    if not len(ranks):
        return values[valid]
    target = np.arange(1, BINS, dtype=np.int64)*len(column)
    idx = ranks.searchsorted(target)
    lo = np.maximum(idx-1, 0)
    hi = np.minimum(idx, len(ranks)-1)
    nearest = np.where(target-ranks[lo] <= ranks[hi]-target, lo, hi)
    return values[valid][np.unique(nearest)]


def _split(codes, residual):
    """Find the best split from the cumulative counts and residual sums."""
    n, d = codes.shape
    bins = d*BINS
    count = np.bincount(codes.ravel(), minlength=bins)
    sums = np.zeros(bins, np.int64)
    np.add.at(sums, codes, residual[:, None])
    left = count.reshape(d, BINS).cumsum(1).ravel()
    mass = sums.reshape(d, BINS).cumsum(1).ravel()
    total = int(residual.sum())
    best, num, den = None, 0, 1
    # SSE reduction is (n*mass - left*total)^2 / (n*left*(n-left)).
    # The node size n is common to all candidates. Strict comparison keeps
    # the first feature and smallest cut at equal gain. Never split at zero.
    for i in np.flatnonzero((left >= MIN_LEAF) & (left <= n-MIN_LEAF)):
        size = int(left[i])
        a = (n*int(mass[i])-size*total)**2
        b = size*(n-size)
        if a*den > num*b:
            best, num, den = divmod(int(i), BINS), a, b
    return best


def fit(x, y):
    """Fit a JSON-safe model on integer old-minus-alternative error counts."""
    x, y = _features(x), np.asarray(y)
    n, d = x.shape
    if (not 1 <= n <= MAX_ROWS or y.shape != (n,) or y.dtype.kind not in 'iu'
            or int(y.min()) < -MAX_ERROR or int(y.max()) > MAX_ERROR):
        raise ValueError('Expected one signed benefit in [-9216,9216] per training row')
    target = y.astype(np.int64)*SCALE
    mean = _rounded(target.sum(), n)
    residual = target-mean
    cuts = [_cuts(col) for col in x.T]
    codes = np.empty_like(x)
    for j, values in enumerate(cuts):
        codes[:, j] = j*BINS+np.searchsorted(values, x[:, j], side='left')

    def grow(rows, depth):
        r = residual[rows]
        if depth and len(rows) >= 2*MIN_LEAF:
            split = _split(codes[rows], r)
            if split is not None:
                j, b = split
                cut = int(cuts[j][b])
                left = x[rows, j] <= cut
                return [j, cut, grow(rows[left], depth-1), grow(rows[~left], depth-1)]
        leaf = _rounded(r.sum(), len(r)*SHRINK)
        # No sibling sees these rows again during this round.
        residual[rows] -= leaf
        return leaf

    rows = np.arange(n)
    trees = [grow(rows, DEPTH) for _ in range(ROUNDS)]
    if (np.abs(residual) >= RESIDUAL_BOUND).any():
        raise ArithmeticError('Residual bound violated')
    return dict(n_features=d, scale=SCALE, mean=mean, trees=trees)


def _checked(model, x):
    x = _features(x)
    if (not isinstance(model, dict) or model.get('scale') != SCALE
            or model.get('n_features') != x.shape[1] or type(model.get('mean')) is not int
            or abs(model['mean']) > MAX_ERROR*SCALE or not isinstance(model.get('trees'), list)
            or len(model['trees']) != ROUNDS):
        raise ValueError('Invalid model or feature width')

    def check(node, depth):
        if type(node) is int and abs(node) < RESIDUAL_BOUND:
            return
        if (not depth or not isinstance(node, list) or len(node) != 4
                or type(node[0]) is not int or not 0 <= node[0] < x.shape[1]
                or type(node[1]) is not int or not 0 <= node[1] <= MAX_FEATURE):
            raise ValueError('Invalid tree')
        check(node[2], depth-1)
        check(node[3], depth-1)

    for tree in model['trees']:
        check(tree, DEPTH)
    return x


def predict(model, x):
    """Vectorized integer scores. Positive favors the alternative."""
    x = _checked(model, x)

    def evaluate(node):
        if type(node) is int:
            return node
        j, cut, left, right = node
        return np.where(x[:, j] <= cut, evaluate(left), evaluate(right))

    scores = np.full(len(x), model['mean'], np.int64)
    for tree in model['trees']:
        scores += evaluate(tree)
    return scores


def reference(model, x):
    """Independent row-wise walk with Python integer accumulation."""
    x = _checked(model, x)
    result = np.empty(len(x), np.int64)
    for i, row in enumerate(x):
        score = model['mean']
        for tree in model['trees']:
            branch = tree
            while isinstance(branch, list):
                j, cut, low, high = branch
                branch = high if int(row[j]) > cut else low
            score += branch
        result[i] = score
    return result
