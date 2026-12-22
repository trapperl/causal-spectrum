"""Exact affine summation for native circuit signs. No field or test data needed."""
from fractions import Fraction
from bqp_experiment_v5 import binary_kernel, bitlist, decision_polynomial, substitute
from global_measurement import _Quadratic, _Budget, _signed_sum, _fold
from joint_compiler import shared_parity


def hidden_direction(poly, live):
    """Find one direction with affine derivative by a linear kernel calculation."""
    rows = {}
    for m in poly:
        if m.bit_count() == 3:
            for b in bitlist(m):
                rows[m ^ b] = rows.get(m ^ b, 0) ^ b
    return next(binary_kernel(rows.values(), live), 0)


def reduce_direction(poly, live, v):
    """Sum along v, assumed nonzero with affine derivative. Use a zero pivot section."""
    x = v & -v
    constant = linear = 0
    for m in poly:
        if not m:
            continue
        if m & v == m:
            constant ^= 1
        if m.bit_count() >= 2:
            for b in bitlist(m):
                if (m ^ b) & ~v == 0:
                    linear ^= b
    linear &= ~x
    reduced = frozenset(m for m in poly if not m & x)
    if not linear:
        if constant:
            return frozenset(), 0, 0
        return reduced, live ^ x, 2
    y = 1 << (linear.bit_length()-1)
    eq = set(bitlist(linear ^ y))
    if constant:
        eq.add(0)
    return substitute(reduced, y, eq), live ^ x ^ y, 2


def axes(poly, live):
    """Use sparse incidence lists for all currently accessible coordinate steps."""
    hits = {x:set() for x in bitlist(live)}
    high = {x:0 for x in hits}
    p = set()

    def toggle(m):
        add = m not in p
        if add:
            p.add(m)
        else:
            p.remove(m)
        for b in bitlist(m):
            if add:
                hits[b].add(m)
            else:
                hits[b].remove(m)
            if m.bit_count() == 3:
                high[b] += 1 if add else -1

    for m in poly:
        toggle(m)
    scale = 1
    while True:
        x = min((b for b in hits if not high[b]), key=lambda b:len(hits[b]), default=0)
        if not x:
            return frozenset(p), live, scale
        eq = {m ^ x for m in hits[x]}
        for m in tuple(hits[x]):
            toggle(m)
        del hits[x]
        live ^= x
        if eq == {0}:
            return frozenset(), 0, 0
        if eq:
            y = max(eq)
            eq.remove(y)
            for m in tuple(hits[y]):
                toggle(m)
                for r in eq:
                    toggle((m ^ y) | r)
            del hits[y]
            live ^= y
        scale *= 2


def affine_sum(poly, live):
    """Exhaust affine differences, returning a cubic core and its raw multiplier."""
    scale = 1
    while True:
        poly, live, k = axes(poly, live)
        scale *= k
        v = hidden_direction(poly, live)
        if not v:
            return poly, live, scale
        poly, live, k = reduce_direction(poly, live, v)
        scale *= k


def quadratic_sum(poly, live):
    q = _Quadratic(live.bit_length())
    for m in poly:
        if not m:
            q.linear ^= 1
        elif m.bit_count() == 1:
            q.linear ^= m << 1
        else:
            a, b = bitlist(m)
            q.product(a << 1, b << 1)
    average, pairs = q.average()
    return average * (1 << live.bit_count()), 2*pairs


def evaluate(gates, output=0, *, tables=False):
    """Return (exact probability or None, diagnostics). No recursion on splits."""
    poly, live, h = decision_polynomial(gates, output)
    assert h % 2 == 0
    stats = dict(original=live.bit_count())
    poly, live, scale = affine_sum(poly, live)
    stats.update(remaining=live.bit_count(), terms=len(poly))
    cubic = [m for m in poly if m.bit_count() == 3]
    parity = shared_parity(cubic)
    if not scale:
        total = 0
        stats.update(method='zero')
    elif not cubic:
        total, rank = quadratic_sum(poly, live)
        stats.update(method='quadratic', ranks=[rank])
    elif parity:
        bit = parity & -parity
        tail = set(bitlist(parity ^ bit))
        total = 0
        ranks = []
        for value in (tail, tail | {0}):
            branch = substitute(poly, bit, value)
            z, rank = quadratic_sum(branch, live ^ bit)
            total += z
            ranks.append(rank)
        stats.update(method='split', ranks=ranks)
    elif tables:
        # Relabel holes left by affine_sum before entering the original V2 code.
        rename = {b:1 << i for i,b in enumerate(bitlist(live))}
        dense = frozenset(sum(rename[b] for b in bitlist(m)) for m in poly)
        p, l, extra = _fold(dense, (1 << len(rename))-1, stats)
        try:
            total = _signed_sum(p, l, 0, 2_000_000, 16, stats) * (1 << extra)
        except _Budget:
            return None, dict(stats, method='limit')
        stats.update(method='table')
    else:
        return None, dict(stats, method='unresolved')
    sign = Fraction(total * scale, 1 << (h//2))
    if abs(sign) > 1:
        raise ArithmeticError('invalid expectation')
    return (1-sign)/2, stats
