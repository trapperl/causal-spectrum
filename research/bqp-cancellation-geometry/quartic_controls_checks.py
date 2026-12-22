"""Run python quartic_controls_checks.py with assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

from block_compiler_checks import mix, truth
from bqp_experiment_v5 import reference
from joint_compiler_checks import panel
from product_compiler import multiply
from product_compiler_checks import circuit, formula, quartic
from quadratic_peel import evaluate_products, peel
from quartic_controls import evaluate, pair_ranks, plan, solve


def check(result, sign):
    a, b = result['sign']
    assert a <= sign <= b and b-a <= F(1, 2)


def algebra():
    rng = Random(77019)
    total = 0
    for n in range(4, 11):
        live = (1 << n)-1
        for i in range(18):
            poly = frozenset(m for m in range(live+1) if m.bit_count() <= 4 and not rng.randrange(5))
            d = rng.choice((-1, 0, 1, 2))
            sign = F(2)**(d-n)*truth(n, poly)
            for limit in (None, 2):
                check(evaluate(live, poly, d, rank_limit=limit, cap=None, sums=None), sign)
            k = 1 + (i % 2)
            products, residual, info = peel(poly, k, trials=None)
            assert info['residual rank'] <= info['input rank']
            for a, b in products:
                residual ^= multiply(a, b)
            assert residual == poly
            check(evaluate_products(live, poly, d, k=k, trials=None, cap=None, sums=None), sign)
            total += 1
    print(total, 'random phases, direct signed counts at exponents -1 through 2,',
          'ordinary, heavy-pair and product routes')
    for n in (8, 12):
        p = mix(rng, n, quartic(n//4))
        check(evaluate_products((1 << n)-1, p), F(truth(n, p), 1 << n))
    print('Two linearly mixed products checked against enumeration')


def guarded(groups, size):
    return {(1 << i) | (7 << (groups+3*(i*size+j)))
            for i in range(groups) for j in range(size)}


def controls():
    # Five exceptional directions meet the unit-scale threshold. Fewer
    # groups admit a short list of actual controls instead.
    for g in (1, 2, 5):
        p = guarded(g, 26)
        result = evaluate((1 << (g+78*g))-1, p)
        check(result, ((1+F(3, 4)**26)/2)**g)
        if g == 5:
            assert result['reason'] == 'derivative cancellation'
        else:
            assert len(result['forms']) == g
        print('Groups', g, result['reason'], result['stats'])
    # A hidden parity spread over six coordinates.
    mask = (1 << 6)-1
    p = {(1 << i) | (7 << (6+3*j)) for i in range(6) for j in range(30)}
    result = evaluate((1 << 96)-1, p)
    assert result['forms'] == (mask,)
    check(result, (1+F(3, 4)**30)/2)
    print('Recovered hidden guard', mask, 'in', result['stats']['slices'], 'slices')
    p = {15 << (4*i) for i in range(11)}
    assert set(pair_ranks(p).values()) == {2}
    result = evaluate((1 << 44)-1, p, sums=0)
    check(result, F(7, 8)**11)
    assert result['reason'] == 'block cancellation'
    print('Eleven blocks, no sums', result)
    assert plan(p, d=1).forms is not None
    # Extend a block across another by an invertible substitution x0 -> x0+x4.
    # A suitable annihilator still leaves the next block available.
    q = p | {30}
    result = evaluate((1 << 44)-1, q, sums=0)
    check(result, F(7, 8)**11)
    assert result['reason'] == 'block cancellation'
    # All these lower terms are invisible to the top-form proof.
    q |= {7 << i for i in range(42)} | {3 << i for i in range(43)}
    assert evaluate((1 << 44)-1, q, sums=0)['reason'] == 'block cancellation'
    print('Overlapping quartets and arbitrary lower terms retained the certificate')
    # Heavy pairs can appear with arbitrarily many independent partners.
    p = {3 | (3 << (2*i+2)) for i in range(30)} | {15 << 62}
    result = evaluate((1 << 66)-1, p, rank_limit=2)
    assert result['stats']['heavy endpoints'] == 2
    check(result, (F(3, 4)+F(1, 4)*F(1, 2)**30)*F(7, 8))
    print('Heavy pair rank', max(pair_ranks(p).values()), 'controls', result['forms'])
    # The global sign changes scale. Blind use of the unit-scale cutoff is wrong.
    p = {15 << (4*i) for i in range(11)}
    check(evaluate((1 << 44)-1, p, d=1, sums=None), 2*F(7, 8)**11)
    assert 'sign' not in evaluate((1 << 44)-1, p, d=1, sums=0)
    assert 'sign' not in evaluate((1 << 44)-1, p, cap=0)
    assert 'sign' not in evaluate_products(65535, quartic(4), trials=0)
    assert 'sign' not in evaluate_products(65535, quartic(4), terms=1)
    print('Scaled result and discovery, signed-term and sum caps verified')


def products():
    # The former obstruction has a single dense product on top of a
    # rank-two residual. At n=20 linear controls alone exceed 65536 leaves.
    for flip in (False, True):
        g, out = circuit(20, flip, extra=True)
        assert solve(g, out)['label'] == 'UNRESOLVED'
        r = solve(g, out, products=1)
        p = formula(20, flip, extra=True)
        assert r['interval'] == (p, p) and r['label'] == ('YES' if flip else 'NO')
        print('Gate test', r['label'], r['discovery'], r['stats']['quadratic sums'], 'sums')
    # Two products with shared *bits*, plus a low-rank remainder. They
    # use different pairings and cannot be read as a disjoint-pair network.
    n = 12
    parts = [{(1 << (4*i+j)) | (1 << (4*i+k)) for i in range(n)}
             for j, k in ((0, 1), (2, 3), (0, 2), (1, 3))]
    poly = multiply(*parts[:2]) ^ multiply(*parts[2:]) ^ {15 << (4*n)}
    r = evaluate_products((1 << (4*n+4))-1, poly, k=2)
    # Independently convolve the 16 possible values of the four group parities.
    counts = Counter({0: 1})
    one = [sum(1 << j for j, part in enumerate(parts) if min(part) & x == min(part))
           for x in range(16)]
    for _ in range(n):
        new = Counter()
        for state, count in counts.items():
            for step in one:
                new[state ^ step] += count
        counts = new
    sign = F(sum(c*(-1)**((s & 3 == 3)+(s & 12 == 12))
                 for s, c in counts.items()), 16**n)*F(7, 8)
    check(r, sign)
    assert r['sign'] == (sign, sign)
    print('Two interacting products on 52 bits, exact by independent convolution', r)


def replay():
    labels = Counter()
    promised = 0
    for g, o in panel():
        r = solve(g, o)
        labels[r['label']] += 1
        if 'interval' not in r:
            continue
        p = reference(g, o)[0]
        lo, hi = r['interval']
        assert lo <= p <= hi
        expected = 'NO' if p <= F(1, 3) else 'YES' if p >= F(2, 3) else 'GAP'
        if r['label'] == 'UNRESOLVED':
            if expected != 'GAP':
                assert r['promise_label'] == expected
                promised += 1
        else:
            assert r['label'] == expected
    print('Standalone pass on original panel, all intervals checked', dict(labels),
          'additional promised labels', promised)


if __name__ == '__main__':
    algebra()
    controls()
    products()
    replay()
