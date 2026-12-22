"""Run python product_compiler_checks.py with assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from random import Random

from block_compiler_checks import mix, truth
from bqp_experiment_v5 import reference
from cancellation_budget import reduce_phase
from joint_compiler_checks import panel
from predictive_compiler import forecast
from product_compiler import count, evaluate, multiply, solve
from rewrite_budget import declare, inline, solve as old, split


def circuit(n, flip=False, extra=False):
    """Form the same quartic using crossed intermediate pairs on the diagonal."""
    left, right, out = range(4*n, 4*n+3)
    gates = [('H', i) for i in range(4*n)]

    def term(a, b, c, d):
        block = [('CCX', a, b, left), ('CCX', c, d, right)]
        gates.extend(block+[('CCX', left, right, out)]+block[::-1])

    for i in range(n):
        for j in range(n):
            x, y, u, v = 4*i, 4*i+1, 4*j+2, 4*j+3
            if i == j:
                term(x, u, y, v)
            else:
                term(x, y, u, v)
    if extra:
        fresh = range(out+1, out+5)
        gates.extend(('H', i) for i in fresh)
        term(*fresh)
    return gates+[('X', out)]*flip, out


def formula(n, flip=False, extra=False):
    p = (1-F(1, 2**n))**2/4
    if extra:
        p = (1-(1-2*p)*F(7, 8))/2
    return 1-p if flip else p


def quartic(n):
    return frozenset((3 << (4*i)) | (12 << (4*j)) for i in range(n) for j in range(n))


def algebra():
    rng = Random(1301)
    runs = Counter()
    for n in range(4, 13):
        live = (1 << n)-1
        pool = [m for m in range(1 << n) if m.bit_count() <= 2]
        for _ in range(20):
            a, b, r = [{m for m in pool if rng.randrange(2)} for _ in range(3)]
            p = multiply(a, b) ^ r
            stats = Counter()
            expected = truth(n, p)
            result = count(live, p, stats=stats)
            assert result == expected
            assert count(live, mix(rng, n, p)) == expected
            if stats['verified products']:
                assert stats['product sums'] == 4
                runs['four sums'] += 1
            elif stats['small support']:
                runs['small support'] += 1
            elif stats['linear factors']:
                runs['linear factor'] += 1
            else:
                runs['degree below four'] += 1
    print('180 products with overlaps and lower terms, each also linearly mixed, direct enumeration', dict(runs))

    counts = Counter()
    for n in range(5, 11):
        live = (1 << n)-1
        pool = [m for m in range(1 << n) if m.bit_count() <= 3]
        for _ in range(12):
            a, b = [{m for m in pool if m.bit_count() == 2 and rng.randrange(3) == 0}
                    for _ in range(2)]
            p = multiply(a, b) ^ {m for m in pool if rng.randrange(4) == 0}
            z, rad = evaluate(live, p, approximate=True)
            assert abs(z-truth(n, p)) <= rad <= 1 << (n-2)
            counts['cubic remainders'] += 1
            arbitrary = {m for m in range(1 << n) if m.bit_count() <= 4 and rng.randrange(4) == 0}
            result = evaluate(live, arbitrary, approximate=True)
            if result is None:
                counts['arbitrary declined'] += 1
            else:
                z, rad = result
                assert abs(z-truth(n, arbitrary)) <= rad <= 1 << (n-2)
                counts['arbitrary certified'] += 1
    print('Intervals against enumeration', dict(counts))

    n = 4
    live = (1 << (4*n))-1
    p = quartic(n)
    assert count(live, p, row_cap=0) is None
    assert count(live, p, pair_cap=0) is None
    # Independent disjoint cubics have bias (3/4)^k. The extra term
    # prevents a lift to a single quadratic remainder.
    for k in (4, 16):
        q = p | {7 << (4*n+3*i) for i in range(k)}
        width = 4*n+3*k
        stats = Counter()
        assert count((1 << width)-1, q) is None
        z, rad = evaluate((1 << width)-1, q, approximate=True, stats=stats)
        expected = (1-2*formula(n))*F(3, 4)**k
        assert abs(F(z, 1 << width)-expected) <= F(rad, 1 << width) <= F(1, 4)
        print('Extra cubic triples', k, 'bias radius', F(rad, 1 << width),
              'bounded cubics', stats['bounded cubics'])
    print('Row and candidate stops verified')


def circuits():
    for n in (2, 4, 6, 8, 12, 20, 32):
        for flip in (False, True):
            g, o = circuit(n, flip)
            p = formula(n, flip)
            before = old(g, o, variables=None)
            after = solve(g, o, variables=None, fallback=False)
            assert after['probability'] == p and after['label'] == ('YES' if flip else 'NO')
            stats = after['stats']
            assert stats['nodes']+stats['retired'] == after['allowance']
            if n >= 4:
                assert stats['verified products'] == 1 and stats['product sums'] == 4
                assert before['primary_label'] == 'UNRESOLVED'
            if n >= 20:
                assert before['label'] == 'UNRESOLVED' and before['interval'] == (0, 1)
            if n <= 4:
                assert reference(g, o)[0] == p
            if not flip:
                f = forecast(g, o, variables=None)
                v, poly, d = reduce_phase(f)
                assert d == 2*n and v.bit_count() == 8*n
                initial = declare(f)
                assert initial.d == 4*n
                final = inline(initial, Counter())
                assert final.work == 9 and not final.checks and final.d == 0
                print('n', n, 'gates', len(g), 'old with fallback', before['label'],
                      'new exact both labels, rows', stats['wedge rows'],
                      'sums', stats['product sums'])
    # Test every possible one-dimensional cut on a small product.
    node = inline(declare(forecast(*circuit(2))), Counter())
    from bqp_experiment_v5 import bitlist
    from parity_sets import _span
    assert all(q.work == 9 for l in _span(tuple(bitlist(node.live))) if l for q in split(node, l))
    print('All 255 nonzero parities at n=2 retained degree four on both slices')
    for flip in (False, True):
        gates, o = circuit(20, flip, extra=True)
        assert solve(gates, o)['label'] == 'UNRESOLVED'
        assert (formula(20, flip, extra=True) >= F(2, 3) if flip else
                formula(20, flip, extra=True) <= F(1, 3))
    print('Additional independent quartic, n=20, both promised labels still unresolved')


def replay():
    labels = Counter()
    fallbacks = 0
    for gates, o in panel():
        r = solve(gates, o)
        p = reference(gates, o)[0]
        assert r['interval'][0] <= p <= r['interval'][1]
        label = 'YES' if p >= F(2, 3) else 'NO' if p <= F(1, 3) else 'GAP'
        assert r['label'] == label
        labels[label] += 1
        fallbacks += 'fallback' in r
    print('1650 original simulations', dict(labels), 'bounded fallbacks', fallbacks)


if __name__ == '__main__':
    algebra()
    circuits()
    replay()
