"""Run from this directory; --portfolio also reproduces the archived solver comparison."""
from fractions import Fraction
from math import comb
from random import Random
import sys
from unittest.mock import patch

from bqp_experiment_v5 import reference
from late_readout import _evaluate_cut, analyze
from late_readout_families import changed_comparison, equality, product_parity
from live_fair_average import xor_bounds
from shared_value_messages import decide


def small_checks():
    rng = Random(784)
    for _ in range(100):
        sites = [0, 7, 17, 31, 43, 57]
        seeds = set(rng.sample(sites, rng.randrange(7)))
        gates = [('H', q) for q in sorted(seeds)]
        for _ in range(12):
            name, arity = rng.choice([('CCX', 3), ('CX', 2), ('X', 1)])
            gates.append((name, *rng.sample(sites, arity)))
        out = rng.choice(sites)
        p = reference(gates, out)[0]
        for cut in range(len(seeds), len(gates)+1):
            result = _evaluate_cut(gates, seeds, len(seeds), cut, out, 8192)
            assert result.certificate.lower == result.certificate.upper == p
        for budget in (1, 64):
            r = analyze(gates, out, budget)
            assert r is None or r.certificate.lower == r.certificate.upper == p
        q, alt = rng.sample([v for v in sites if v != out], 2)
        gates.append(rng.choice([('CX', q, out), ('CCX', q, alt, out)]))
        gates.extend([('X', out)]*rng.randrange(3))
        bound = xor_bounds(gates, out, 64)
        assert bound is None or bound.lower <= reference(gates, out)[0] <= bound.upper
    assert analyze([('H', 7), ('H', 7), ('CX', 7, 1)], 1, 8) is None
    assert xor_bounds([('H', 0), ('CX', 0, 1), ('H', 1), ('CX', 1, 0)], 0, 8) is None
    print('100 random gate lists: every cut matched the independent statevector.')


def positive_checks():
    for m in (4, 8, 16, 32, 64, 128):
        for flip in (False, True):
            g, o = product_parity(m, flip)
            p = Fraction(sum(comb(m, j)*3**(m-j) for j in range(3, m+1, 4)), 4**m)
            p = 1-p if flip else p
            res = analyze(g, o, 16)
            assert res.certificate.lower == res.certificate.upper == p and res.peak_rows <= 16
            if m == 4:
                assert reference(g, o)[0] == p
            if m == 8:
                assert xor_bounds(g, o, 1024) is None
                cert = decide(g, o)
                assert cert.lower == cert.upper == p
                with patch('live_fair_average.late_readout', return_value=None), \
                        patch('live_fair_average.xor_bounds', return_value=None), \
                        patch('live_fair_average.agreement_bound', return_value=None):
                    assert decide(g, o).label == 'UNRESOLVED'
            for adjacent in (True, False):
                g, o = equality(m, adjacent, flip)
                p = Fraction(1, 4) + Fraction(1, 2**m)
                p = 1-p if flip else p
                if adjacent:
                    res = analyze(g, o, 24)
                    assert res.certificate.lower == res.certificate.upper == p
                    assert res.peak_rows <= 24
                else:
                    bound = xor_bounds(g, o, 8)
                    assert bound.lower <= p <= bound.upper and bound.label == ('YES' if flip else 'NO')
                    if m == 8:
                        assert analyze(g, o, 32) is None
                        result = decide(g, o)
                        assert result.label == bound.label and result.method == bound.method
                if m == 4:
                    assert reference(g, o)[0] == p
    print('Through 128 pairs: nonlinear products and adjacent equality exact; separated equality decided.')


def comparison_probability(gates, m):
    # Independently count thresholds displaced by the actual second low-word permutation.
    first = 2*m + 6*m + 7*m
    ops = gates[first:first+4*m]
    assert all(g[0] == 'CCX' and all(m <= q < 2*m-2 for q in g[1:]) for g in ops)
    total = 0
    for y in range(1 << (m-2)):
        z = y
        for _, a, b, t in ops:
            if (z >> (a-m)) & (z >> (b-m)) & 1:
                z ^= 1 << (t-m)
        total += abs(y-z)
    return Fraction(4*total, 1 << (2*m))


def missed_checks(portfolio):
    small, out = changed_comparison(5)
    assert reference(small, out)[0] == comparison_probability(small, 5)
    for m, p in [(10, Fraction(8405, 131072)), (12, Fraction(19275, 262144))]:
        for flip in (False, True):
            g, o = changed_comparison(m, flip)
            assert comparison_probability(g, m) == p <= Fraction(1, 4)
            actual = decide(g, o)
            assert actual.label == ('YES' if flip else 'NO')
            assert actual.lower <= (1-p if flip else p) <= actual.upper
            with patch('live_fair_average.agreement_bound', return_value=None), \
                    patch('shared_value_messages.threshold_analysis', return_value=None):
                assert decide(g, o).label == 'UNRESOLVED'
            if portfolio:
                from cancellation_geometry_v75 import decide as archived
                assert archived(g, o).label == 'UNRESOLVED'
            print(f'{m}-bit words, flip={flip}: current {actual.label}, true {1-p if flip else p}', flush=True)


if __name__ == '__main__':
    small_checks()
    positive_checks()
    missed_checks('--portfolio' in sys.argv)
