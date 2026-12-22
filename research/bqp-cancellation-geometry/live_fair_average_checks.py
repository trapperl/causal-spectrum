"""Regression circuits and independent checks for streaming fair-seed averaging."""
from fractions import Fraction
from math import comb
from random import Random
from unittest.mock import patch

from bqp_experiment_v5 import reference
from live_fair_average import analyze, factor_bounds, move_late_parity
from live_fair_families import delayed_products, full_denominator, modulo_circuit
from shared_value_messages import decide, solve


def expected(n, modulus, flip):
    p = Fraction(sum(comb(n, j) for j in range(0, n+1, modulus)), 1 << n)
    return 1-p if flip else p


def controls():
    rng = Random(1377)
    for _ in range(250):
        seeds = rng.sample(range(8), rng.randrange(9))
        gates = [('H', q) for q in seeds]
        for _ in range(32):
            name, k = rng.choice([('X', 1), ('CX', 2), ('CCX', 3)])
            gates.append((name, *rng.sample(range(8), k)))
        out = rng.randrange(8)
        p = reference(gates, out)[0]
        exact, peak = analyze(gates, out, 256)
        assert exact.lower == exact.upper == p and peak <= 256
        partial, _ = analyze(gates, out, 3)
        assert partial is None or partial.lower == partial.upper == p
    assert analyze([('H', 0), ('H', 0)], 0, 8)[0] is None
    assert analyze([('H', 0), ('CX', 0, 1), ('H', 1)], 0, 8)[0] is None
    sparse = [('H', 100000), ('CX', 100000, 300000), ('CCX', 100000, 300000, 9)]
    assert analyze(sparse, 9, 2)[0].lower == Fraction(1, 2)


def interleaved(groups, length):
    n = groups*length
    gates = [('H', q) for q in range(n)]
    for j in range(length):
        for g in range(groups):
            b, u, v = j*groups+g, n+2*g, n+2*g+1
            gates += [('CCX', b, v, u), ('CCX', b, u, v), ('CX', b, u)]
    acc = n+2*groups
    gates.append(('X', acc))
    for g in range(groups):
        u = n+2*g
        hit, new = acc+1, acc+2
        gates += [('X', u), ('X', u+1), ('CCX', u, u+1, hit), ('CCX', hit, acc, new)]
        acc = new
    return gates, acc


if __name__ == '__main__':
    controls()
    for source, out in [([], 0), ([('X', 77)], 77), ([('H', 1)], 1),
                        ([('H', 1), ('H', 5), ('CCX', 1, 5, 7)], 7),
                        ([('H', 1), ('H', 5), ('CCX', 1, 5, 7), ('X', 7)], 7)]:
        gates, measured = full_denominator(source, out)
        p = reference(source, out)[0]
        lifted = reference(gates, measured)[0]
        seed_count = sum(g[0] == 'H' for g in gates)
        assert lifted.denominator == 1 << seed_count
        assert abs(lifted-(3*p*p-2*p**3)) == Fraction(1, 1 << seed_count)
        if p <= Fraction(1, 3):
            assert lifted <= Fraction(1, 3)
        if p >= Fraction(2, 3):
            assert lifted >= Fraction(2, 3)
    for n in (2, 8, 14, 32, 128, 512):
        for flip in (False, True):
            gates, out = modulo_circuit(n, flip)
            exact, peak = analyze(gates, out, 6)
            assert exact.lower == exact.upper == expected(n, 3, flip) and peak <= 6
            if n in (8, 14):
                with patch('shared_value_messages.live_average', return_value=None):
                    assert decide(gates, out).label == 'UNRESOLVED'
                assert decide(gates, out).lower == solve(gates, out).lower == exact.lower
            if n <= 8:
                assert reference(gates, out)[0] == exact.lower
    print('One pass through 512 bits: at most 6 local rows, both polarities exact.')
    for k in (2, 8, 40):
        gates, out = interleaved(k, 8)
        exact, peak = analyze(gates, out, 6)
        assert peak <= 6 and exact.lower == expected(8, 3, False)**k
    print('40 interleaved counters: 6 rows per join, exact.')
    for n in (8, 14):
        for flip in (False, True):
            gates, out = modulo_circuit(n, flip, delayed_parity=True)
            cert = decide(gates, out)
            print(f'Two passes, n={n}, flip={flip}: {cert.label}, exact {expected(n, 6, flip)}', flush=True)
            if n == 8:
                assert reference(gates, out)[0] == expected(n, 6, flip)
            assert cert.lower == cert.upper == expected(n, 6, flip)
            assert cert.method == 'live average with an early parity accumulator'
            assert analyze(gates, out, (1 << n)-1)[0] is None
    for n in (8, 32, 128, 512):
        gates, out = modulo_circuit(n, delayed_parity=True)
        rewritten = move_late_parity(gates, out)
        exact, peak = analyze(rewritten, out, 12)
        assert peak <= 12 and exact.lower == exact.upper == expected(n, 6, False)
    rng = Random(647)
    for _ in range(60):
        gates = [('H', i) for i in range(5)]
        for _ in range(16):
            name, arity = rng.choice([('X', 1), ('CX', 2), ('CCX', 3)])
            gates.append((name, *rng.sample(range(7), arity)))
        gates += [('CCX', 0, rng.randrange(1, 6), 6) for _ in range(5)]
        gates += [('X', 6)]*rng.randrange(3)
        rescheduled = move_late_parity(gates, 6)
        if rescheduled is not None:
            assert reference(rescheduled, 6)[0] == reference(gates, 6)[0]
    print('Second read through 512 bits: at most 12 local rows after moving its parity.')
    for n in (8, 14, 20, 26):
        counts = {(0, 0): 1}
        for _ in range(n//2):
            after = {}
            for (r, parity), w in counts.items():
                for step, toggle, mass in ((0, 0, 1), (1, 0, 2), (2, 1, 1)):
                    key = (r+step) % 3, parity ^ toggle
                    after[key] = after.get(key, 0)+mass*w
            counts = after
        for flip in (False, True):
            gates, out = delayed_products(n, flip)
            p = Fraction(counts[0, 0], 1 << n)
            p = 1-p if flip else p
            cert = factor_bounds(gates, out, 6)
            assert cert.lower <= p <= cert.upper and cert.label == ('YES' if flip else 'NO')
            if n <= 14:
                assert decide(gates, out).label == cert.label
            if n == 8:
                assert reference(gates, out)[0] == p
    print('Marginals decided delayed products through 26 bits without pricing the joint event.')
    print('250 random fair-seed circuits matched an independent exact simulator.')
