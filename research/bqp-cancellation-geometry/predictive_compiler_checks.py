"""Run python predictive_compiler_checks.py with standard Python."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

from bqp_experiment_v5 import binary_kernel, reference
from function_compiler import Unsupported
from function_compiler_checks import random_nested
from joint_turns_checks import random_circuit, hidden_turns
from predictive_compiler import cut_rank, forecast, quadratic_sum, solve
from rewrite_compiler import compile_paths
from rewrite_compiler_checks import guarded


def native_phase(n, linear, edges, flip=False):
    """Two guards multiply a quadratic, followed by a masked zero readout."""
    c, d, u, v, minus, out = range(n, n+6)
    h = [('H', i) for i in range(n+2)]
    f = [('CX', i, u) for i in linear]
    f += [('CCX', i, j, u) for i, j in edges]+[('CCX', c, d, v)]
    gates = h+[('X', minus), ('H', minus)]+f+[('CCX', u, v, minus)]+f[::-1]+h
    for i in range(n+2):
        gates += [('H', out+i+1), ('CCX', out+i+1, i, out)]
    return gates+[('X', out)]*flip, out


def split_pairs(r, flip=False):
    # The first uses accumulate a linear term. Pair mates are separated even
    # after sorting H gates by next use.
    return native_phase(2*r, range(2*r), [(i, i+r) for i in range(r)], flip)


def scale():
    for r in (1, 2, 4, 8, 16, 32, 64):
        gates, out = guarded(r)
        first = forecast(gates, out, reorder=False)
        later = forecast(gates, out)
        assert first.warning.rank == r and later.warning.rank == 1
        assert first.sign() == later.sign() == (F(3, 4)+F(1, 4 << r))**2
        for flip in (False, True):
            g, o = split_pairs(r, flip)
            result = solve(g, o, budget=16)
            p = result['plan']
            expected = (-1)**flip*(F(3, 4)+F((-1)**r, 4 << r))**2
            assert p.warning.rank == r and p.evaluations == 16
            assert result['method'] == 'quadratic' and p.sign() == expected
            assert result['label'] == ('YES' if flip else 'NO')
            if r <= 2:
                assert result['probability'] == reference(g, o)[0]
            if not flip:
                print('Pairs', r, 'original ranks', first.warning.rank, later.warning.rank,
                      'new rank', p.warning.rank, 'lower bound', p.warning.minimum_nodes,
                      'quadratic sums', p.evaluations, 'live bits', p.live.bit_count())
    g, o = split_pairs(8)
    try:
        compile_paths(g, o)
    except Unsupported as exc:
        assert str(exc) == 'predicate node cap'
    else:
        raise AssertionError('expected diagram overflow')
    assert solve(g, o, budget=0, nodes=100)['reason'] == 'predicted diagram overflow'
    print('8 split pairs, previous next-use path compiler exhausted 100000 nodes')
    # A small lower bound does not certify a safe diagram.


def algebra():
    rng = Random(840)
    for n in range(1, 9):
        for _ in range(40):
            terms = frozenset(m for m in range(1 << n)
                              if m.bit_count() <= 2 and rng.randrange(2))
            edges = [e for e in terms if e.bit_count() == 2]
            signs = [(-1)**sum(m & x == m for m in terms) for x in range(1 << n)]
            assert quadratic_sum((1 << n)-1, terms) == sum(signs)
            for i in range(n+1):
                rank = cut_rank(edges, (1 << i)-1)
                residuals = {tuple(signs[x::1 << i]) for x in range(1 << i)}
                assert (1 << rank) <= len(residuals) <= (2 << rank)
    print('320 quadratic truth tables, every cut and exact signed sum verified')


def dense():
    rng = Random(64822)
    for n in (4, 8, 12, 18, 32, 64):
        edges = [e for e in combinations(range(n), 2) if rng.randrange(2)]
        g, o = native_phase(n, (), edges)
        p = forecast(g, o)
        assert p.evaluations <= 16
        masks = [(1 << i) | (1 << j) for i, j in edges]
        if n <= 18:
            gap = sum((-1)**sum(m & x == m for m in masks) for x in range(1 << n))
            assert p.sign() == (F(3, 4)+F(gap, 4 << n))**2
        # For all sizes verify the squared Walsh gap from
        # the polar kernel, without reusing the quadratic elimination.
        rows = [0]*n
        for a, b in edges:
            rows[a] ^= 1 << b
            rows[b] ^= 1 << a
        kernel = list(binary_kernel(rows, (1 << n)-1))
        cancels = any(sum(m & x == m for m in masks) % 2 for x in kernel)
        square = 0 if cancels else 1 << (n+len(kernel))
        # 16*s = (3+gap/2^n)^2. Isolate the linear term.
        bias_sq = F(square, 1 << (2*n))
        assert (16*p.sign()-9-bias_sq)**2 == 36*bias_sq
        if n == 18:
            cuts = [cut_rank(masks, 1+sum(1 << j for j in subset))
                    for subset in combinations(range(1, n), n//2-1)]
            print('18 variables, balanced cuts up to complement', len(cuts),
                  'minimum rank', min(cuts))
        print('Dense', n, 'edges', len(edges), 'forecast rank', p.warning.rank,
              'sums', p.evaluations, 'sign', p.sign())


def replay():
    rng = Random(6464)
    runs = Counter()
    def check(g, o):
        exact = reference(g, o)[0]
        r = solve(g, o)
        assert r['probability'] == exact
        runs[r['method']] += 1
        p = r['plan']
        if p is not None:
            runs['max checks'] = max(runs['max checks'], len(p.checks))
            if p.evaluations <= 4096:
                assert p.sign(4096) == 1-2*exact
    for _ in range(150):
        check(*random_nested(rng))
    for _ in range(500):
        check(*random_circuit(rng, rng.randint(3, 5), rng.randint(1, 6),
                              rng.randrange(2), targets=1))
    rng = Random(121292)
    for _ in range(800):
        n = rng.randint(3, 6)
        g = []
        for _ in range(rng.randint(1, 32)):
            op, k = rng.choice([('H', 1), ('H', 1), ('CX', 2), ('CCX', 3), ('X', 1)])
            g.append((op, *rng.sample(range(n), k)))
        check(g, rng.randrange(n))
    for _ in range(200):
        check(*random_circuit(rng, 4, rng.randint(2, 6), False, targets=2))
    print('1650 replayed circuits against exact native simulation', dict(runs))
    for on in (False, True):
        r = solve(*hidden_turns(on))
        assert r['label'] == ('YES' if on else 'NO')
        print('Archive', on, r['method'], r['label'])
    assert solve([('H', 2)], 2, variables=0)['method'] == 'path'
    assert solve([], 0)['probability'] == 0
    assert solve([('X', 0)])['probability'] == 1


if __name__ == '__main__':
    algebra()
    scale()
    dense()
    replay()
