"""Exact, possibly inconclusive certificates for explicit binary quadratic checks.

From bqp-cancellation-geometry import sudoku.rank_bridge. As in
predictive_compiler, a polynomial is a frozenset of monomial masks.
Each member of checks is one failure polynomial, equal to zero on success.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from bqp_experiment_v5 import substitute
from predictive_compiler import ONE, ZERO, _simplify, quadratic_sum
from .xor_moments import linear


def _validate(n, polys):
    if n < 0 or any(t < 0 or t.bit_length() > n or t.bit_count() > 2
                    for p in polys for t in p):
        raise ValueError("expected quadratic polynomials on n bits")


def compiler_count(n, checks):
    """Reuse the unmodified compiler. None means unresolved constraints."""
    checks = set(checks) - {ZERO}
    _validate(n, checks)
    live, _, residual, impossible = _simplify((1 << n)-1, ZERO, checks)
    if impossible:
        return 0
    return None if residual else 1 << live.bit_count()


@dataclass(frozen=True)
class Bounds:
    lower: Fraction
    upper: Fraction
    witness: int | None

    @property
    def verdict(self):
        if self.lower > 0:
            return "SAT"
        return "UNSAT" if self.upper < 1 else "unknown"


def _system(live, checks, features, weighted):
    """Return sum w, vector sum w*phi, Gram matrix sum w*phi*phi'."""
    @lru_cache(None)
    def total(p, support):
        if not support:
            return quadratic_sum(live, p)
        free, phase, remaining, impossible = _simplify(live, p, support)
        if remaining:
            raise ArithmeticError("affine restriction left unresolved checks")
        return 0 if impossible else quadratic_sum(free, phase)

    @lru_cache(None)
    def moment(p, support):
        value = total(p, support)
        if not weighted:
            return value
        return ((len(checks)-2)*value - sum(total(p ^ g, support) for g in checks)) // 2

    b = [(moment(q, s)-moment(q ^ g, s)) // 2 for g, q, s in features]
    gram = []
    for g, q, s in features:
        row = []
        for h, r, u in features:
            t, v = q ^ r, s | u
            row.append((moment(t, v)-moment(t ^ g, v)-moment(t ^ h, v)
                        + moment(t ^ g ^ h, v)) // 4)
        gram.append(row)
    return moment(ZERO, frozenset()), b, gram


def _fit(system):
    mass, b, gram = system
    a = linear([row + [y] for row, y in zip(gram, b)])
    return Fraction(mass) - sum(x*y for x, y in zip(a, b)), a


def _cost(system, a):
    mass, b, gram = system
    return mass + sum(x*(sum(y*z for y, z in zip(row, a))-2*v)
                      for x, v, row in zip(a, b, gram))


def _witness(live, checks, features, a):
    # A negative cost splits additively. Keep the coefficients fixed.
    word = 0
    while live:
        bit = live & -live
        live ^= bit

        def restrict(value):
            def sub(p):
                return substitute(p, bit, value)
            terms = [(sub(g), sub(q), frozenset(map(sub, s)) - {ZERO})
                     for g, q, s in features]
            return tuple(map(sub, checks)), terms

        left, terms = restrict(ZERO)
        if _cost(_system(live, left, terms, True), a) < 0:
            checks, features = left, terms
        else:
            word |= bit
            checks, features = restrict(ONE)
    if any(checks):
        raise ArithmeticError("invalid witness")
    return word


def certify(n, checks, phases=(ZERO,), *, supported=()):
    """Fit all g_i * (-1)^q for supplied q. Preserve failure multiplicities.

    Each extra (i, q, equations) adds the same feature restricted to the
    common zeros of the supplied affine equations. Index i is zero-based.
    """
    checks, phases = tuple(checks), tuple(phases)
    _validate(n, checks + phases)
    live = (1 << n)-1
    features = [(g, q, frozenset()) for g in checks for q in phases]
    for i, q, equations in supported:
        s = frozenset(equations) - {ZERO}
        _validate(n, (q, *s))
        if not 0 <= i < len(checks) or any(t.bit_count() > 1 for p in s for t in p):
            raise ValueError("expected a check index and affine support")
        features.append((checks[i], q, s))
    upper, _ = _fit(_system(live, checks, features, False))
    cost, a = _fit(_system(live, checks, features, True))
    word = _witness(live, checks, features, a) if cost < 0 else None
    return Bounds(-cost, upper, word)


def add_known_zero(n, checks):
    """Add selector bit n. The zero word is unique iff checks is UNSAT."""
    checks = tuple(checks)
    _validate(n, checks)
    t = 1 << n
    # Replace the constant term by t. A separate factored lift below
    # preserves the product-of-affines promise when factors are supplied.
    lifted = [g ^ ONE ^ {t} if 0 in g else g for g in checks]
    guards = [frozenset([1 << j, t | (1 << j)]) for j in range(n)]
    return tuple(lifted + guards)*2


def add_known_zero_factored(n, factors):
    """Product-preserving variant for a list of pairs of affine factors."""
    from predictive_compiler import _product

    def lift(p):
        _validate(n, (p,))
        if any(t.bit_count() > 1 for t in p):
            raise ValueError("expected affine factors")
        return p ^ ONE ^ {1 << n} if 0 in p else p

    products = [_product(lift(a), lift(b)) for a, b in factors]
    return tuple(products)*2 + add_known_zero(n, ())
