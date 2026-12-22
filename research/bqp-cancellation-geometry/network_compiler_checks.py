"""Run python network_compiler_checks.py with assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

from block_compiler_checks import truth, mix
from bqp_experiment_v5 import reference
from joint_compiler_checks import panel
from network_compiler import bias_bound, decide, discover, factored, solve
from predictive_compiler import _rank
from product_compiler import multiply
from product_compiler_checks import circuit, formula


def expanded(products, low=()):
    p = frozenset(low)
    for a, b in products:
        p ^= multiply(a, b)
    return p


def height(n, poly):
    """Independent brute-force parity of unordered disjoint quartic partitions."""
    top = [m for m in poly if m.bit_count() == 4]
    for k in range(n//4, 0, -1):
        odd = set()
        for choice in combinations(top, k):
            mask = 0
            for m in choice:
                mask |= m
            if mask.bit_count() == 4*k:
                odd.symmetric_difference_update((mask,))
        if odd:
            return k
    return 0


def algebra():
    rng = Random(13013)
    total = mixed = 0
    for t in range(1, 7):
        n = 2*t
        live = (1 << n)-1
        pairs = [3 << (2*i) for i in range(t)]
        low = [m for m in range(1 << n) if m.bit_count() <= 2]
        for j in range(24):
            products = [tuple({m for m in pairs if rng.randrange(2)} for _ in range(2))
                        for _ in range(rng.randrange(1, 9))]
            remainder = {m for m in low if not rng.randrange(4)}
            p = expanded(products, remainder)
            plan = factored(live, products, remainder)
            found = discover(live, p)
            z = truth(n, p)
            assert plan.rank == found.rank == 2*height(n, p)
            assert plan.count() == found.count() == z
            assert plan.columns == len(plan.pairs)
            assert expanded(plan.factors, plan.remainder) == p
            assert expanded(found.factors, found.remainder) == p
            assert abs(F(z, 1 << n)) <= bias_bound(plan.rank)
            if j < 4:
                assert 2*height(n, mix(rng, n, p)) == plan.rank
                mixed += 1
            total += 1
    print(total, 'random networks checked by enumeration and quartic partitions,',
          mixed, 'linear mixtures checked for invariant lower bound')
    assert discover(127, {15, 113}) is None
    assert discover(7, {7}) is None
    try:
        factored(7, [({3}, {6})])
    except ValueError:
        pass
    else:
        raise AssertionError('overlapping pairs accepted')
    assert bias_bound(18) > F(1, 3) > bias_bound(20)
    print('Nonmembers rejected. Bias limits at ranks 18 and 20:', bias_bound(18), bias_bound(20))


def graphs():
    # Compare the optimal rank with both a partition witness and the
    # expectation over independent Bernoulli(1/4) pair products.
    t = 5
    edges = list(combinations(range(t), 2))
    totals = Counter()
    for graph in range(1 << len(edges)):
        active = [ij for k, ij in enumerate(edges) if graph >> k & 1]
        p = {(3 << (2*i)) | (3 << (2*j)) for i, j in active}
        plan = discover((1 << (2*t))-1, p)
        assert plan.rank == 2*height(2*t, p)
        z = sum((-1)**sum((x >> i) & (x >> j) & 1 for i, j in active)
                * 3**(t-x.bit_count()) for x in range(1 << t))
        assert plan.count() == z
        assert abs(F(z, 4**t)) <= bias_bound(plan.rank)
        totals[plan.rank] += 1
    print('Every graph on five pairs verified, by rank', dict(totals))
    for n in range(1, 6):
        p = {1 | (14 << (3*i)) for i in range(n)}
        assert height(3*n+1, p) == 1
        assert F(truth(3*n+1, p), 1 << (3*n+1)) == (1+F(3, 4)**n)/2
        if n >= 2:
            assert discover((1 << (3*n+1))-1, p) is None
    print('Shared guard identity verified through five triples')


def random_matrix_checks():
    # Test the recurrence on the larger matrix family produced by pivoting.
    rng = Random(25435)
    tests = 0
    for t in (2, 4, 6, 8, 10):
        for _ in range(20):
            entries = [(i, j, rng.randrange(16)) for i, j in combinations(range(t), 2)]
            def rank(y):
                rows = [0]*t
                for i, j, mask in entries:
                    # Encoding 1 + y_i + y_j + y_i*y_j, with selectable coefficients.
                    a, b = (y >> i) & 1, (y >> j) & 1
                    mon = 8 if y < 0 else 1 | a << 1 | b << 2 | (a*b) << 3
                    if (mask & mon).bit_count() % 2:
                        rows[i] ^= 1 << j
                        rows[j] ^= 1 << i
                return _rank(rows)
            r = rank(-1)
            expected = sum(F(1, 1 << (rank(y)//2)) for y in range(1 << t))/(1 << t)
            assert expected <= bias_bound(r)
            tests += 1
    print(tests, 'random conditional matrices checked on every assignment')


def dense(n):
    g = [('H', i) for i in range(4*n)]
    block = [('CCX', 2*i, 2*i+1, 4*n+i//n) for i in range(2*n)]
    return g+block+[('CCX', 4*n, 4*n+1, 4*n+2)]+block[::-1], 4*n+2


def circuits():
    for n in (2, 4, 20, 32):
        for flip in (False, True):
            for extra in (False, True):
                g, o = circuit(n, flip, extra)
                answer = solve(g, o)
                assert answer['probability'] == formula(n, flip, extra)
                assert answer['label'] == ('YES' if flip else 'NO')
                assert answer['rank'] == 2+2*extra
                assert solve(g, o, sums=0)['label'] == 'UNRESOLVED'
                if n == 20 and extra:
                    print('Previous obstruction', answer)
    n = 128
    g, o = dense(n)
    ans = solve(g, o, variables=None)
    assert ans['route'] == 'declarations' and ans['rank'] == 2
    assert ans['probability'] == formula(n)
    print(len(g), 'gates,', n*n, 'implicit quartics,', ans['columns'],
          'column queries,', ans['sums'], 'quadratic sums, exact', ans['label'])
    for k in (9, 10, 23):
        products = [({3 << (4*i)}, {12 << (4*i)}) for i in range(k)]
        plan = factored((1 << (4*k))-1, products)
        result = decide(plan, sums=0)
        assert result['label'] == ('GAP' if k >= 10 else 'UNRESOLVED')
        assert decide(plan, d=k, sums=0)['label'] == 'UNRESOLVED'
        lo, hi = result['interval']
        assert lo <= (1-F(7, 8)**k)/2 <= hi
        print('Disjoint quartics', k, 'rank', plan.rank, 'no sums', result['label'])


def replay():
    results = Counter()
    for gates, output in panel():
        result = solve(gates, output)
        results[result['label']] += 1
        if result['label'] == 'UNRESOLVED':
            continue
        p = reference(gates, output)[0]
        a, b = result['interval']
        assert a <= p <= b
        assert result['label'] == ('NO' if p <= F(1, 3) else 'YES' if p >= F(2, 3) else 'GAP')
    print('Standalone pass on original panel, all returned labels verified', dict(results))


if __name__ == '__main__':
    algebra()
    graphs()
    random_matrix_checks()
    circuits()
    replay()
