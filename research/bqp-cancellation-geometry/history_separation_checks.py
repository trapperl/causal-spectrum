"""Run python history_separation_checks.py with assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from random import Random

from bqp_experiment_v5 import reference
from history_defects import audit, product
from history_separation import Problem, solve, verify, _dot
from joint_compiler_checks import panel


def physical():
    # Two X gates return zero. A proposed state after gate one interpolates
    # from the correct label to a wrong trajectory ending at one.
    g = [('X', 0)]*2
    zero, one = product([0]), product([1])
    for j in range(17):
        a = F(j, 16)
        r = audit(g, 0, 1, [[(1-a, zero), (a, one)], [(1, one)]])
        assert r['squared_defects'] == (2*(1-a)**2, 2*a*a)
        assert r['trial_probability'] == 1
        assert r['total'] >= 1 and (r['total'] == 1) == (a == F(1, 2))
    # An entangled history on a large register, stored as two product terms.
    n = 96
    g = [('H', 0)]+[('CX', 0, i) for i in range(1, n)]
    z = product([0]*n)
    h = [[(1, z+product([1]*i+[0]*(n-i)))] for i in range(1, n+1)]
    r = audit(g, 0, n, h)
    assert r['total'] == 0 and r['trial_probability'] == F(1, 2)
    h[-1] = [(1, z)]
    r = audit(g, 0, n, h)
    assert r['total'] == 1 and r['worst_gate'] == n
    print('17 mixed paths, equality at the interpolated midpoint. 96-wire path and bad final gate checked.')
    # Worst promise endpoint under recursive majority. The false middle
    # state is obtained by copying the answer and reversing the preparation.
    p = F(1, 3)
    for _ in range(5):
        p = 3*p*p-2*p**3
    small, large = 2*(1-(1-p)**2), 2*(1-p*p)
    assert small < F(1, 36) < large
    print('Two-step reduction, squared HS defects at the amplified endpoint',
          round(float(small), 7), round(float(large), 7))


def direct_density():
    # Independent dense rational check on three wires, including coherences.
    from history_defects import _ket
    rng = Random(5417)
    def vec(terms):
        out = []
        for x in range(8):
            u = 0
            for c, factors in _ket(3, terms):
                w = c
                for j, v in enumerate(factors):
                    w *= v[(x >> j) & 1]
                u += w
            out.append(u)
        return out
    def act(v, gate):
        op, *qs = gate
        b = 1 << qs.pop()
        mask = sum(1 << i for i in qs)
        if op == 'H':
            return [v[i ^ b]-v[i] if i & b else v[i]+v[i ^ b] for i in range(8)]
        return [v[i ^ b] if i & mask == mask else v[i] for i in range(8)]
    def matrix(state, gate=None):
        out = [0]*64
        for weight, terms in state:
            a = vec(terms)
            if gate:
                a = act(a, gate)
            norm2 = sum(x*x for x in a)
            for i in range(64):
                out[i] += weight*a[i//8]*a[i%8]/norm2
        return out
    g = [('H', 0), ('CX', 0, 2), ('X', 1), ('CCX', 2, 1, 0)]*4
    h, defects = [], []
    last = [(F(1), product([0]*3))]
    for gate in g:
        trial = [(weight, [(j, [(1, rng.randrange(-2, 3)) for _ in range(3)])
                            for j in (1, 2)]) for weight in (F(1, 3), F(2, 3))]
        h.append(trial)
        defects.append(sum((x-y)**2 for x, y in zip(matrix(last, gate), matrix(trial))))
        last = trial
    r = audit(g, 1, 3, h)
    assert list(r['squared_defects']) == defects
    assert r['trial_probability'] == sum(matrix(last)[9*i] for i in range(8) if i & 2)
    print('16 neighboring mixed-state comparisons against explicit density matrices')


def duplicated(n, flip=False):
    out = 4*n
    g = []
    for i in range(n):
        a, b, c, d = range(4*i, 4*i+4)
        g += [('H', a), ('H', b), ('CCX', a, b, c), ('CCX', a, b, d)]
    g += [('CX', 4*i+j, out) for i in range(n) for j in (2, 3)]
    return g+[('X', out)]*flip, out


def obstruction():
    reflections = 0
    for n in range(1, 5):
        gs, o = duplicated(n)
        p = Problem(gs, o)
        assert p.length == 4*n+1
        x = {0: F(1)}
        for t in range(1, 2*n+1):
            y = Counter()
            for i, a in x.items():
                for j, b in p.column(t, i).items():
                    y[j] += a*b
            x = {i: a for i, a in y.items() if a}
        assert _dot(x, x) == 1 and max(map(abs, x.values())) == F(3, 4)**n
        assert reference(gs, o)[0] == 0
        # Preserve the largest tested coordinates at the cut and reverse
        # the untested component. Check the whole remaining trajectory.
        cap = (F(1, 3)*F(16, 9)**n).__floor__()
        kept = set(sorted(x, key=lambda i: -abs(x[i]))[:cap])
        z = {i: a if i in kept else -a for i, a in x.items()}
        assert all(z[i] == x[i] for i in kept)
        sign = 2*sum((x[i]**2 for i in kept), F(0))-1
        assert sign <= F(-1, 3) and _dot(z, z) == 1
        for t in range(2*n+1, p.length+1):
            y = Counter()
            for i, a in z.items():
                for j, b in p.column(t, i).items():
                    y[j] += a*b
            z = {i: a for i, a in y.items() if a}
            assert _dot(z, z) == 1
        assert z.get(0, 0) == sign
        reflections += 1
    print(reflections, 'reflected unit histories reached the opposite promise')
    n = 64
    result = solve(*duplicated(n), limit=12)
    assert result['label'] == 'UNRESOLVED'
    print('Duplicated products, 1..4 blocks verified. At 64 blocks, fixed frame row lower bound',
          (F(8, 9)*F(16, 9)**n).__ceil__(), 'for squared error budget <= 1/9')
    print('At 64 blocks, rows needed at the cut for promise separation alone',
          (F(1, 3)*F(16, 9)**n).__floor__()+1)


def replay():
    counts = Counter()
    for j, (g, o) in enumerate(panel()):
        result = solve(g, o, limit=24)
        p = reference(g, o)[0]
        expected = 'NO' if p <= F(1, 3) else 'YES' if p >= F(2, 3) else 'GAP'
        lo, hi = result['interval']
        assert lo <= p <= hi
        proof = verify(g, o, result['certificate'])
        assert proof['interval'] == (lo, hi)
        if 'challenge' in result:
            problem = Problem(g, o)
            v = result['challenge']
            assert v[problem.length, 0] == F(2, 3) and _dot(v, v) <= 4*problem.length
            assert max(map(abs, problem.violations(v).values())) == result['max_violation']
        if result['label'] != 'UNRESOLVED':
            assert result['label'] == expected
            counts['unconditional'] += 1
        elif 'promise_label' in result:
            if expected == 'GAP':
                counts['promise-only on gap'] += 1
            else:
                assert expected == result['promise_label']
                counts['promise-only on promised input'] += 1
        else:
            counts['open'] += 1
        if not result['error_squared']:
            counts['exact'] += 1
        if j == 182:
            print('Panel index 182', result['stats'], 'probability interval', lo, hi,
                  'promise-only', result.get('promise_label'), 'reference', p)
    print('1650 panel intervals and reassembled proofs, row cap 24', dict(counts))


if __name__ == '__main__':
    physical()
    direct_density()
    obstruction()
    replay()
