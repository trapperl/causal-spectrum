"""Certify cancellation or find linear controls for a check-free quartic phase."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

from bqp_experiment_v5 import bitlist, substitute
from cancellation_budget import cancellation_plan
from function_compiler import Unsupported
from joint_compiler import _slices
from parity_sets import _span, basis, sliced_sum
from predictive_compiler import forecast
from rewrite_budget import declare, inline


@dataclass(frozen=True)
class Plan:
    forms: tuple | None  # None means certified small, never a resource stop.
    reason: str
    epsilon: F
    stats: dict


def _top(poly):
    return frozenset(m for m in poly if m.bit_count() == 4)


def _restrict(top, forms):
    for f in basis(forms):
        x = f & -f
        top = _top(substitute(top, x, set(bitlist(f ^ x))))
    return top


def _derivatives(top):
    rows = {}
    for m in top:
        for b in bitlist(m):
            rows.setdefault(b, set()).add(m ^ b)
    return rows


def _support(cubic):
    # Linear forms obtained by contracting two slots of the cubic.
    rows = {}
    for m in cubic:
        for b in bitlist(m):
            rows[m ^ b] = rows.get(m ^ b, 0) ^ b
    return basis(rows.values())


def pair_ranks(poly):
    """Rank of every nonzero two-coordinate contraction of the top form."""
    by_pair = {}
    for m in _top(poly):
        for a, b in combinations(bitlist(m), 2):
            key = a | b
            i, j = bitlist(m ^ key)
            rows = by_pair.setdefault(key, {})
            rows[i] = rows.get(i, 0) ^ j
            rows[j] = rows.get(j, 0) ^ i
    return {key: len(basis(rows.values())) for key, rows in by_pair.items()}


def _common(top):
    # A linear factor of a four-form is determined on one witness quartet.
    witness = min(top)
    bits = tuple(bitlist(witness))
    extensions = dict.fromkeys(bits, 0)
    for m in top:
        missing = witness & ~m
        if missing.bit_count() == 1:
            extensions[missing] ^= m & ~witness
    for f in _span(tuple(b | extensions[b] for b in bits)):
        if f and not _restrict(top, (f,)):
            return f
    return 0


def _regular(top, eps, stats, cap):
    """Find a subspace spanned by directions with short cubic plans."""
    h = 0
    while F(1, 1 << h) > eps*eps/2:
        h += 1
    rows = _derivatives(top)
    high, equations = [], {}
    for b in sorted(rows):
        for v in _span(high):
            if cap is not None and stats['derivative trials'] >= cap:
                raise Unsupported('derivative trial cap')
            stats['derivative trials'] += 1
            cubic = rows[b].copy()
            for x in bitlist(v):
                cubic ^= rows[x]
            cert = cancellation_plan(cubic, (eps*eps/2)**2, tests=cap)
            stats['rank tests'] += cert.tests
            if cert.forms is not None:
                for x in bitlist(v):
                    equations[x] |= b
                stats['largest cubic list'] = max(stats['largest cubic list'], len(cert.forms))
                break
        else:
            high.append(b)
            equations[b] = b
            stats['exceptional directions'] += 1
            if len(high) == h:
                return None
    return tuple(equations.values())


def _shorten(top, forms):
    forms = basis(forms)
    for i in range(len(forms)-1, -1, -1):
        skip = forms[:i]+forms[i+1:]
        if not _restrict(top, skip):
            forms = skip
    # A coordinate cover can be cheaper than the support cuts.
    left, cover = top, []
    while left and len(cover) < len(forms):
        counts = Counter(b for m in left for b in bitlist(m))
        b = max(counts, key=lambda b: (counts[b], -b))
        cover.append(b)
        left = {m for m in left if not m & b}
    if not left and len(cover) < len(forms):
        forms = basis(cover)
    assert not _restrict(top, forms)
    return forms


def _check_limit(limit):
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError('expected a nonnegative integer limit or None')


def plan(poly, d=0, *, cap=10000, rank_limit=None):
    """Return a proof plan. Unsupported indicates a practical budget stop."""
    poly = frozenset(poly)
    if type(d) is not int or any(m < 0 or m.bit_count() > 4 for m in poly):
        raise ValueError('expected a degree <= 4 phase and integer exponent')
    _check_limit(cap)
    _check_limit(rank_limit)
    eps = F(1, 4 << max(0, d))
    original = top = _top(poly)
    stats = Counter()
    forms = []

    def finish(reason, small=False):
        if small:
            return Plan(None, reason, eps, dict(stats))
        stats['initial controls'] = len(forms)
        return Plan(_shorten(original, forms), reason, eps, dict(stats))

    if not top:
        return finish('already cubic')
    f = _common(top)
    if f:
        forms.append(f)
        return finish('shared parity')
    if rank_limit is not None:
        fixed = 0
        for pair, rank in sorted(pair_ranks(top).items()):
            if rank > rank_limit and not pair & fixed:
                fixed |= pair
        forms.extend(bitlist(fixed))
        stats['heavy endpoints'] = len(forms)
        top = _restrict(top, forms)
        if not top:
            return finish('heavy pairs')
    regular = _regular(top, eps, stats, cap)
    if regular is None:
        return finish('derivative cancellation', True)
    forms.extend(regular)
    top = _restrict(top, regular)
    bound4 = F(1)
    while top:
        rows = _derivatives(top)
        quartet = min(top)
        # Future directions lie in the radical of each of the four derivatives.
        cuts = basis(f for b in bitlist(quartet) for f in _support(rows[b]))
        assert len(cuts) >= 4
        stats['blocks'] += 1
        bound4 *= F(151, 256)
        if bound4 <= eps**4:
            return finish('block cancellation', True)
        forms.extend(cuts)
        top = _restrict(top, cuts)
    return finish('linear controls')


def evaluate(live, poly, d=0, *, cap=10000, sums=65536, rank_limit=None):
    """Return an interval for 2**d times uniform bias, or an explicit stop."""
    _check_limit(sums)
    poly = frozenset(poly)
    if live < 0 or any(m < 0 or m & ~live for m in poly):
        raise ValueError('invalid live bits')
    stats = Counter()
    try:
        result = plan(poly, d, cap=cap, rank_limit=rank_limit)
        stats.update(result.stats)
        eps = result.epsilon
        forms = result.forms
        if forms is None:
            center, radius = F(0), eps
        else:
            stats['controls'] = len(forms)
            if sums is not None and (1 << len(forms)) > sums:
                raise Unsupported('control slice cap')

            def visit(v, p, i):
                if i < len(forms):
                    a, b = (visit(w, q, i+1) for w, q in _slices(v, p, forms[i]))
                    return (a[0]+b[0])/2, (a[1]+b[1])/2
                assert not _top(p)
                stats['slices'] += 1
                cert = cancellation_plan(p, eps**2, tests=cap)
                stats['rank tests'] += cert.tests
                if cert.forms is None:
                    stats['bounded cubics'] += 1
                    return F(0), eps
                cost = 1 << len(cert.forms)
                if sums is not None and stats['quadratic sums']+cost > sums:
                    raise Unsupported('quadratic sum cap')
                stats['quadratic sums'] += cost
                return F(sliced_sum(v, p, cert.forms), 1 << v.bit_count()), F(0)

            center, radius = visit(live, poly, 0)
        scale = F(2)**d
        assert radius*scale <= F(1, 4)
        return dict(sign=(scale*(center-radius), scale*(center+radius)),
                    reason=result.reason, forms=forms, stats=dict(stats))
    except (Unsupported, RecursionError) as exc:
        return dict(reason=str(exc), stats=dict(stats))


def solve(circuit, output=0, *, variables=2048, products=0, **options):
    """Use only a complete check-free phase from the existing declaration."""
    try:
        root = declare(forecast(circuit, output, variables=variables))
        node = inline(root, Counter()) if root.checks else root
        if node is None or node.checks:
            raise Unsupported('requires a check-free phase through degree four')
    except (Unsupported, RecursionError) as exc:
        return dict(label='UNRESOLVED', reason=str(exc))
    if products:
        from quadratic_peel import evaluate_products
        info = evaluate_products(node.live, node.phase, node.d, k=products, **options)
    else:
        info = evaluate(node.live, node.phase, node.d, **options)
    if 'sign' not in info:
        return dict(label='UNRESOLVED', **info)
    a, b = info['sign']
    lo, hi = max(F(0), (1-b)/2), min(F(1), (1-a)/2)
    assert lo <= hi and hi-lo <= F(1, 4)
    label = ('NO' if hi <= F(1, 3) else 'YES' if lo >= F(2, 3) else
             'GAP' if lo > F(1, 3) and hi < F(2, 3) else 'UNRESOLVED')
    if label == 'UNRESOLVED':
        info['promise_label'] = 'NO' if hi < F(2, 3) else 'YES'
    return dict(label=label, interval=(lo, hi), **info)
