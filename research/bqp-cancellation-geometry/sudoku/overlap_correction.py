"""Convert an upper list into rational corrections supported on pairs."""
from bqp_experiment_v5 import substitute
from predictive_compiler import ONE, ZERO, _product
from .rank_bridge import _cost, _fit, _system, _validate


def _large_residuals(n, checks, features, a):
    """Search prefixes using sums of squared residual, without refitting."""
    m = len(checks)
    stack = [((1 << n)-1, 0, checks, features)]
    while stack:
        live, word, gs, terms = stack.pop()
        if (m-1)**2*_cost(_system(live, gs, terms, False), a) < 1:
            continue
        if not live:
            hits = [i for i, g in enumerate(gs) if g == ONE]
            if len(hits) > 1:
                residual = 1-sum(c*(-1 if q == ONE else 1)
                                 for c, (g, q, s) in zip(a, terms)
                                 if g == ONE and not s)
                yield word, hits, residual
            continue
        bit = live & -live
        for v in (ZERO, ONE):
            def sub(p):
                return substitute(p, bit, v)
            restricted = [(sub(g), sub(q), frozenset(map(sub, s)) - {ZERO})
                          for g, q, s in terms]
            stack.append((live ^ bit, word | (bit if v else 0),
                          tuple(map(sub, gs)), restricted))


def corrections(n, factors, terms):
    """Yield (weight, i, j, phase, equations) correcting V-1 for i != j.

    terms is the supported list from rank_bridge, with no implicit terms.
    A failed upper fit raises ValueError. No completeness promise is needed.
    """
    factors = tuple(factors)
    m = len(factors)
    for pair in factors:
        _validate(n, pair)
        if any(t.bit_count() > 1 for p in pair for t in p):
            raise ValueError("expected affine factors")
    checks = tuple(_product(x, y) for x, y in factors)
    terms = [(j, q, frozenset(s)-{ZERO}) for j, q, s in terms]
    for j, q, s in terms:
        _validate(n, (q, *s))
        if not 0 <= j < m or any(t.bit_count() > 1 for p in s for t in p):
            raise ValueError("invalid feature")
    features = [(checks[j], q, s) for j, q, s in terms]
    cost, a = _fit(_system((1 << n)-1, checks, features, False))
    if cost >= 1:
        raise ValueError("the list is not an upper certificate")
    for c, (j, q, s) in zip(a, terms):
        if not c:
            continue
        for i in range(m):
            if i == j:
                continue
            yield 2*c, i, j, q, s
            for b, (k, r, u) in zip(a, terms):
                if b:
                    require = frozenset(p ^ ONE for p in factors[k])
                    yield -c*b, i, j, q ^ r, s | u | require
    for word, hits, residual in _large_residuals(n, checks, features, a):
        point = frozenset(frozenset([1 << j]) ^ (ONE if word >> j & 1 else ZERO)
                          for j in range(n))
        yield (len(hits)-1)*residual**2, hits[0], hits[1], ZERO, point


def upper_list(factors, correction):
    """Return a standard supported list for V minus the supplied correction.

    Coefficients can be recovered by the old rational fit.
    """
    terms = [(j, ZERO, frozenset()) for j in range(len(factors))]
    for _, i, j, phase, support in correction:
        terms.append((j, phase, support | frozenset(p ^ ONE for p in factors[i])))
    return terms


def slice_upper(n, factors, correction):
    """Recover a strict NO list from a correction on (n+1)^2 bits.

    Padded checks ignore all extra bits. No unchecked error bound or
    coefficient is trusted. Refit at each step using the original checks.
    """
    from .rational_transfer import restrict_terms, upper

    factors = tuple(factors)
    checks = tuple(_product(a, b) for a, b in factors)
    _validate(n, checks)
    width = (n+1)**2
    terms = upper_list(factors, correction)
    for i, q, s in terms:
        _validate(width, (q, *s))
        if not 0 <= i < len(checks) or any(t.bit_count() > 1 for p in s for t in p):
            raise ValueError("invalid lifted term")
    for j in reversed(range(n, width)):
        halves = [restrict_terms(terms, 1 << j, v) for v in (ZERO, ONE)]
        terms = min(halves, key=lambda part: upper((1 << j)-1, checks, part))
    if upper((1 << n)-1, checks, terms) >= 1:
        raise ValueError("no strict certificate obtained")
    return terms
