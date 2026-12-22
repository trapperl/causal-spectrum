"""Run python invariant_spaces_checks.py with assertions and SciPy installed."""
from collections import Counter
from fractions import Fraction as F
from random import Random
from bqp_experiment_v5 import parity, reference
from history_separation_checks import duplicated
from invariant_spaces import Plan
from invariant_bridge import detect, solve, moments
from joint_compiler_checks import panel


def swapped(m, source=(), q=0, flip=False):
    start = max([q]+[i for g in source for i in g[1:]])+1
    gates = list(source)
    pairs = [(start+2*i, start+2*i+1) for i in range(m)]
    gates += [('H', b) for a, b in pairs] + [('H', q)]
    layer = []
    for a, b in pairs:
        layer += [('CX', a, b), ('CCX', q, b, a), ('CX', a, b)]
    return gates+layer*2+[('H', q)]+[('X', q)]*flip, q


def masks():
    small = Plan(*duplicated(4), limit=0)
    assert small.forward()['interval'] == small.joint()['interval'] == (0, 1)
    assert small.stats['unexpanded'] == 1
    for n in (2, 4, 8, 16, 32, 64):
        for bit in (0, 1):
            gates, o = duplicated(n, bit)
            p = Plan(gates, o, bridges=False)
            r = p.forward()
            assert r['probability'] == bit
            assert p.stats['questions'] == 9*n*n+2*n+bit
            assert Plan(gates, o, bridges=False, splits=False).forward()['interval'] == (0, 1)
            if n <= 8:
                j = p.joint()
                assert p.verify(j['certificate'])['probability'] == bit
            if n == 64:
                print('Duplicated', bit, r['stats'], 'exact, no splits gives [0,1]')
    # A direct witness for the threshold using unnormalized integer vectors.
    for m in range(1, 6):
        d = 1 << m
        for y in range(d):
            # In the physical pair basis, use X_L X_R and the swap relation.
            def project(v):
                out = Counter()
                for (q, a, b), c in v.items():
                    for u in range(d):
                        out[q, a ^ u, b ^ u] += c*(-1)**parity(u & y)
                return out
            def equation(v):
                out = Counter()
                for (q, a, b), c in project(v).items():
                    out[q, a, b] += c
                    out[1-q, a, b] -= c*(-1)**parity((a ^ b) & y)
                return {k: c for k, c in out.items() if c}
            for s in (1, -1):
                v = {(0, 0, j): 1 for j in range(d)}
                v.update({(1, j, 0): s for j in range(d)})
                r = equation(v)
                assert bool(r) == (s == -1)
                assert sum(c*c for c in r.values()) == (0 if s == 1 else 8*d*d)
    print('Every syndrome of the threshold construction checked on both signs, m=1..5')
    for m in (2, 3, 4, 8, 64, 128):
        for bit in (0, 1):
            source = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)]+[('X', 2)]*bit
            gs, o = swapped(m, source, 2)
            ans = solve(gs, o)
            p = F(1+2*bit, 4)
            assert ans['probability'] == p and ans['steps'][0]['factor'] == 1
            if m <= 4:
                assert reference(gs, o)[0] == p
            if m == 8:
                assert Plan(gs, o).joint()['interval'] == (0, 1)
            if m == 128:
                print('Swap encoding', m, 'pairs, source', p, 'recovered', ans['interval'])
    locked = [('H', 0)]+[('CX', 0, i) for i in range(1, 7)]
    for block, expected in ((locked, (0, 0)), (locked+[('H', 7), ('CCX', 0, 7, 8)], (0, 1))):
        gs = block+block[::-1]
        assert reference(gs)[0] == 0
        assert Plan(gs, full=True).joint()['interval'] == expected
        assert solve(gs)['probability'] == 0
    print('Local phase obstruction and the scalar bridge checked')


def dense_moments():
    rng = Random(21021)
    counts = Counter()
    for _ in range(160):
        n = rng.randrange(1, 6)
        old = set(rng.sample(range(n), rng.randrange(n+1)))
        g = []
        for _ in range(rng.randint(2, 20)):
            name = rng.choice(['X', 'H']+['CX']*(n > 1))
            g.append((name, *rng.sample(range(n), 1+(name == 'CX'))))
        if sum(t[0]=='H' for t in g) % 2:
            g.append(('H', 0))
        live = [x for x in range(1 << n) if all(i in old or not x >> i & 1 for i in range(n))]
        trace = squares = 0
        for x in live:
            v = [int(i == x) for i in range(1 << n)]
            for name, *qs in g:
                mask = 1 << qs[-1]
                if name == 'H':
                    v = [v[i ^ mask]-v[i] if i & mask else v[i]+v[i ^ mask]
                         for i in range(len(v))]
                else:
                    v = [v[i ^ mask] if name == 'X' or (i >> qs[0]) & 1 else v[i]
                         for i in range(len(v))]
            trace += v[x]
            squares += sum(v[i]**2 for i in live)
        scale = 1 << (sum(t[0]=='H' for t in g)//2)
        a, b = moments(g, old)
        assert (a, b) == (F(trace, len(live)*scale), F(squares, len(live)*scale**2))
        assert not b or b == a*a or 2*a*a <= b
        counts['scalar' if a*a == b else 'non-scalar'] += 1
    print('160 compressed moments against independent dense calculations', dict(counts))
    # A known fresh register makes this a scalar of 1/2. Declaring the
    # same wires old makes the operator non-scalar.
    gs = [('H', 0), ('H', 1), ('CCX', 0, 1, 2), ('H', 0)]
    assert detect(gs)['alpha'] == F(1, 2)
    assert solve(gs)['probability'] == F(1, 4)
    assert not detect([('H', 1), ('H', 2)]+gs)['scalar']
    neg = [('H', 0), ('X', 1), ('H', 1), ('CX', 0, 1), ('H', 0)]
    assert detect(neg)['alpha'] == -1 and solve(neg)['probability'] == 1
    print('Fresh and old compression distinguished. Negative relative phase checked.')
    # Independent end-to-end checks on conditional Clifford suffixes.
    for _ in range(120):
        source = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)]
        gs = source+[('H', 2)]
        for _ in range(14):
            a, b = rng.sample([0, 1, 3, 4, 5], 2)
            gs.append(rng.choice([('H', a), ('CX', a, b), ('X', a),
                                  ('CX', 2, a), ('CCX', 2, a, b)]))
        gs += [('H', 2)]+[('X', 2)]*rng.randrange(2)
        p = reference(gs, 2)[0]
        d = detect(gs, 2)
        if d['scalar']:
            assert 1-2*p == d['factor']/2
        a, b = solve(gs, 2)['interval']
        assert a <= p <= b
    print('120 end-to-end conditional Clifford suffixes checked')


def replay():
    counts = Counter()
    for i, (g, o) in enumerate(panel()):
        u = reference(g, o)[0]
        p = Plan(g, o)
        f = p.forward()
        l, h = f['interval']
        assert l <= u <= h
        counts['questions'] += p.stats['questions']
        if l == h:
            counts['exact forward'] += 1
            ans = f
        else:
            ans = p.joint()
            a, b = ans['interval']
            assert p.verify(ans['certificate'])['interval'] == (a, b)
            assert a <= u <= b
            counts['joint tightened'] += a > l or b < h
            counts['additional exact'] += a == b
        expected = 'NO' if u <= F(1, 3) else 'YES' if u >= F(2, 3) else 'GAP'
        if ans['label'] != 'UNRESOLVED':
            assert ans['label'] == expected
            counts['unconditional'] += 1
        elif 'promise_label' in ans:
            assert expected == 'GAP' or expected == ans['promise_label']
            counts['conditional on gap' if expected == 'GAP' else 'conditional on promise'] += 1
        else:
            counts['open'] += 1
        if i == 0:
            print('First panel case', f['interval'], 'joint', ans['interval'], 'reference', u)
    assert i == 1649
    print('1650 independent reference checks, width three', dict(counts))


if __name__ == '__main__':
    masks()
    dense_moments()
    replay()
