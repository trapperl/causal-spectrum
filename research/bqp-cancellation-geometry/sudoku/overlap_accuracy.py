"""Deterministic approximate correction for any list of failure bits.

The guarantee concerns every word with at least one failure. This does not
test impossibility. Output uses overlap_correction.py's pair-term format.
"""
from collections import Counter
from fractions import Fraction
from functools import lru_cache

from predictive_compiler import ZERO
from .rank_bridge import _validate


def _reduce(x, modulus):
    while x.bit_length() >= modulus.bit_length():
        x ^= modulus << (x.bit_length()-modulus.bit_length())
    return x


@lru_cache(None)
def _modulus(d):
    """A monic irreducible binary polynomial, by trial division."""
    if d < 1:
        raise ValueError("positive degree required")
    for p in range((1 << d)+1, 2 << d, 2):
        if all(_reduce(p, f) for f in range(3, 1 << (d//2+1), 2)):
            return p
    raise ArithmeticError("no irreducible polynomial")


def _times(x, y, modulus):
    z = 0
    while y:
        if y & 1:
            z ^= x
        y >>= 1
        x = _reduce(x << 1, modulus)
    return z


def masks(m, d):
    """Powering small-bias construction. Repeated masks are intentional."""
    modulus = _modulus(d)
    for a in range(1 << d):
        # Each row represents one component of (1, a, ..., a^(m-1)).
        rows = [0]*d
        power = 1
        for j in range(m):
            for b in range(d):
                rows[b] |= ((power >> b) & 1) << j
            power = _times(power, a, modulus)
        # Gray code over the dual vector, one changed row at a time.
        mask = 0
        yield mask
        for i in range(1, 1 << d):
            mask ^= rows[(i & -i).bit_length()-1]
            yield mask


def prefix_weights(m, scale):
    """Return (j, prefix mask) weights for the approximate OR.

    Absolute correction error is at most 1/scale on every nonzero pattern.
    For small m, use the full set of masks when it is cheaper.
    """
    if not isinstance(scale, int) or scale < 1 or m < 0:
        raise ValueError("expected a positive integer scale and nonnegative m")
    if m == 0:
        return {}
    d = max(1, ((m-1)**2*scale-1).bit_length())
    count = 1 << min(m, 2*d)
    stream = range(count) if m <= 2*d else masks(m, d)
    freq = Counter()
    for s in stream:
        prefix = 0
        while s:
            bit = s & -s
            freq[bit.bit_length()-1, prefix] += 1
            s ^= bit
            prefix ^= bit
    return {key: Fraction(2*v, count) for key, v in freq.items()}


def pair_list(n, checks, scale):
    """Yield (weight, i, j, phase, support) for a pair approximation.

    On a satisfiable input all pair terms vanish at a solution, giving
    error one there. Always verify the strict total error separately.
    """
    checks = tuple(checks)
    _validate(n, checks)
    m = len(checks)
    for (j, prefix), weight in prefix_weights(m, scale).items():
        phase = ZERO
        while prefix:
            bit = prefix & -prefix
            phase ^= checks[bit.bit_length()-1]
            prefix ^= bit
        for i in range(m):
            if i != j:
                yield weight, i, j, phase, frozenset()
