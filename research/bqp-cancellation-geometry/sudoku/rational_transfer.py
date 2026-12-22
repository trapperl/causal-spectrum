"""Conversions for rational_transfer.md, using rank_bridge without solver edits."""

from bqp_experiment_v5 import substitute
from .rank_bridge import ONE, ZERO, _fit, _system, _validate


def restrict_terms(terms, bit, value):
    """Restrict a list of (check index, phase, affine equations)."""
    def sub(p):
        return substitute(p, bit, value)
    return [(i, sub(q), frozenset(map(sub, s)) - {ZERO}) for i, q, s in terms]


def selector_upper(n, m, terms, *, factored=True):
    """Take t=1 in a fit on add_known_zero[_factored]. Drop guards."""
    size = 2*(m+n)
    projected = []
    for i, q, s in restrict_terms(terms, 1 << n, ONE):
        if not 0 <= i < size:
            raise ValueError("invalid selector check index")
        j = i if factored else i % (n+m)
        if j < (2*m if factored else m):
            projected.append((j % m, q, s))
    return projected


def upper(live, checks, terms):
    features = [(checks[i], q, s) for i, q, s in terms]
    return _fit(_system(live, checks, features, False))[0]


def shrink(n, checks, padding, terms):
    """Choose a slice with at most 2^-padding of the original total error.

    n is the unpadded dimension. Only terms may use the high padding bits.
    Refit separately on each candidate half. This cannot increase the cost.
    """
    if n < 0 or padding < 0:
        raise ValueError("negative dimension")
    checks = tuple(checks)
    _validate(n, checks)
    terms = [(i, q, frozenset(s)) for i, q, s in terms]
    for i, q, s in terms:
        _validate(n+padding, (q, *s))
        if not 0 <= i < len(checks) or any(t.bit_count() > 1 for p in s for t in p):
            raise ValueError("invalid feature")
    live = (1 << (n+padding))-1
    if upper(live, checks, terms) >= 1:
        raise ValueError("no upper certificate")
    for j in reversed(range(n, n+padding)):
        bit = 1 << j
        live ^= bit
        halves = [restrict_terms(terms, bit, v) for v in (ZERO, ONE)]
        terms = min(halves, key=lambda side: upper(live, checks, side))
    return terms


def unique_zero_lower(n, checks, find_upper):
    """Promised zero-only solution. The caller supplies the NO constructor.

    find_upper(width, checks) must return a supported feature list on an
    impossible input with width explicit bits, including free bits.
    Returns a list for rank_bridge.certify(n, checks, phases=(), supported=...).
    """
    checks = tuple(checks)
    _validate(n, checks)
    if any(0 in g for g in checks):
        raise ValueError("zero is not a solution")
    padding = (n*len(checks)).bit_length()
    out = []
    current = checks
    prefix = []
    for j in reversed(range(n)):
        bit = 1 << j
        restricted = tuple(substitute(g, bit, ONE) for g in current)
        part = find_upper(j+padding, restricted)
        part = shrink(j, restricted, padding, part)
        cell = frozenset(prefix + [ONE ^ {bit}])
        out.extend((i, q, s | cell) for i, q, s in part)
        prefix.append(frozenset([bit]))
        current = tuple(substitute(g, bit, ZERO) for g in current)
    return out
