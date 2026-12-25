"""130. Integer local likelihood tables for two directions and their relation."""
from functools import lru_cache

import numpy as np


Q = 4096
STENCIL = tuple((i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j)


@lru_cache(maxsize=1)
def orbits():
    """Pool ternary neighbor patterns by the eight symmetries of a square."""
    powers = 3**np.arange(8)
    digits = (np.arange(3**8)[:, None]//powers) % 3
    transforms = []
    for swap in (False, True):
        for r in (-1, 1):
            for c in (-1, 1):
                perm = [STENCIL.index((r*x, c*y) if swap else (r*y, c*x)) for y, x in STENCIL]
                transforms.append(digits[:, perm] @ powers)
    reps, index = np.unique(np.min(transforms, axis=0), return_inverse=True)
    # Unknown stays zero. Interchange negative and positive neighbors.
    reversed_code = np.where(digits[reps] == 0, 0, 3-digits[reps]) @ powers
    reverse = index[reversed_code]
    if not np.array_equal(reverse[reverse], np.arange(len(reps))):
        raise ValueError('Sign reversal must be an involution')
    index.setflags(write=False)
    reverse.setflags(write=False)
    return index, reverse


def rounded(numerator, denominator):
    """Integer quotient with nearest-even ties for nonnegative inputs."""
    a, r = np.divmod(numerator, denominator)
    return a+((2*r > denominator) | ((2*r == denominator) & ((a & 1) == 1)))


def fields(known, positive):
    """Third field is observed only when both directions have been read."""
    if (known.dtype != np.bool_ or positive.dtype != np.bool_
            or known.shape != positive.shape or known.shape[-3:] != (24, 24, 2)
            or (positive & ~known).any()):
        raise ValueError('Invalid observation masks')
    paired = known[..., 0] & known[..., 1]
    flip = paired & (positive[..., 0] ^ positive[..., 1])
    return (np.concatenate((known, paired[..., None]), axis=-1),
            np.concatenate((positive, flip[..., None]), axis=-1))


def context(known, positive):
    digits = known.astype(np.int16)+positive
    code = np.zeros_like(digits)
    for i, (dy, dx) in enumerate(STENCIL):
        code += (3**i)*np.roll(digits, (-dy, -dx), axis=(-3, -2))
    return orbits()[0][code]


def count(known, positive, truth):
    """Count observed contexts against synthetic labels of unmeasured sites."""
    k, x = fields(known, positive)
    if truth.shape != known.shape or truth.dtype != np.bool_ or ((truth ^ positive) & known).any():
        raise ValueError('Training labels disagree with readings')
    label = np.concatenate((truth, (truth[..., 0] ^ truth[..., 1])[..., None]), axis=-1)
    size = len(orbits()[1])
    key = (context(k, x)+np.arange(3)*size)*2+label
    return np.bincount(key[~k], minlength=6*size).reshape(3, size, 2)


def fit(counts):
    """Sign-pool equivalent counts and add one positive and one negative."""
    reverse = orbits()[1]
    if (counts.shape != (3, len(reverse), 2) or counts.dtype != np.int64
            or counts.min() < 0 or counts.max() > 2**31):
        raise ValueError('Invalid training counts')
    ones = counts[..., 1]+counts[:, reverse, 0]+1
    zeros = counts[..., 0]+counts[:, reverse, 1]+1
    return rounded(Q*ones, ones+zeros).clip(1, Q-1).astype('<u2')


def lookup(known, positive, table):
    k, x = fields(known, positive)
    raw = table[np.arange(3), context(k, x)].astype(np.int64)
    return np.where(k, x.astype(np.int64)*Q, raw)


def couple(evidence):
    """Sum each link's two compatible masses, enforcing D = A XOR B.

    A,B,D are proxy probabilities, in units of 1/Q. The local estimates
    are dependent. This is a scoring rule, not an exact joint posterior.
    """
    a, b, d = (evidence[..., i].astype(np.int64, copy=False) for i in range(3))
    m00, m01 = (Q-a)*(Q-b)*(Q-d), (Q-a)*b*d
    m10, m11 = a*(Q-b)*d, a*b*(Q-d)
    z = m00+m01+m10+m11
    if (z <= 0).any():
        raise ValueError('Inconsistent joint evidence')
    return np.stack((rounded(Q*(m10+m11), z), rounded(Q*(m01+m11), z)), axis=-1)


def infer(known, positive, table):
    """Return coupled and direct estimates, with certified links clamped."""
    if (table.shape != (3, len(orbits()[1])) or table.dtype != np.dtype('<u2')
            or table.min() < 1 or table.max() >= Q):
        raise ValueError('Invalid model')
    evidence = lookup(known, positive, table)
    d = evidence[..., 2]
    # Strong but fallible belief in a global relation when all witnesses
    # agree. Leave every unobserved field strictly between zero and one.
    zeros = (d == 0).sum((-1, -2), keepdims=True)
    ones = (d == Q).sum((-1, -2), keepdims=True)
    d[:] = np.where((zeros >= 16) & (ones == 0) & (d != 0), 1, d)
    d[:] = np.where((ones >= 16) & (zeros == 0) & (d != Q), Q-1, d)
    result = np.where(known, positive.astype(np.int64)*Q, couple(evidence).clip(1, Q-1))
    return result, evidence[..., :2]


def neighbors(known, positive):
    """Integer equivalent of 129's practice vote rounded to 12 fractional bits."""
    digits = np.stack((positive, known), axis=-1).astype(np.int32)
    totals = np.zeros_like(digits)
    for dy, dx in STENCIL:
        totals += (1 if dx*dy else 2)*np.roll(digits, (dy, dx), axis=(-4, -3))
    q = rounded(Q*(totals[..., 0]+1), totals[..., 1]+2)
    return np.where(known, positive.astype(np.int64)*Q, q)


def utility(q):
    q = np.asarray(q, dtype=np.int64)
    return q*(Q-q)//1024
