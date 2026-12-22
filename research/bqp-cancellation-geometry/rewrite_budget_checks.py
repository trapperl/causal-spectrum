"""Run python rewrite_budget_checks.py with assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

from block_compiler_checks import chain
from bqp_experiment_v5 import bitlist, reference, substitute
from joint_compiler_checks import panel, disjoint
from predictive_compiler import forecast
from rewrite_budget import task, declare, inline, split, compile_task, solve, _batch


def minors(n, flip=False, alter=False):
    g = [('H', i) for i in range(2 * n)]
    z = {}
    for i, j in combinations(range(n), 2):
        q = 2 * n + len(z)
        g.extend([('CCX', i, n + j, q), ('CCX', j, n + i, q)])
        z[i, j] = q
    flag = 2 * n + len(z)
    o = flag + 1
    for k, (a, b, c, d) in enumerate(combinations(range(n), 4)):
        block = [('CCX', z[a, b], z[c, d], flag), ('CCX', z[a, c], z[b, d], flag), ('CCX', z[a, d], z[b, c], flag)]
        if alter and k == 0:
            block.append(('CX', a, flag))
        g += block + [('H', o + 1 + k), ('CCX', o + 1 + k, flag, o)] + block[::-1]
    return (g + [('X', o)] * flip, o)


def three(k, flip=False, mixed=False):
    flag = 2 * k + 6
    a, b, out = (flag + 1, flag + 2, flag + 3)
    g = [('H', i) for i in range(flag)]
    if mixed:
        # Four fresh bits per guard form, all disjoint. Uniform labels remain uniform.
        for j in range(6):
            for t in range(3):
                w = out+3*k+1+3*j+t
                g.extend([('H', w), ('CX', w, 2*k+j)])
    for j in range(3):
        for i in range(k):
            mask = out + 1 + i + k * j
            block = [('CCX', 2 * k + 2 * j, i, a), ('CCX', 2 * k + 2 * j + 1, i + k, b), ('CCX', a, b, flag)]
            g += block + [('H', mask), ('CCX', mask, flag, out)] + block[::-1]
    return (g + [('X', out)] * flip, out)


def value(node):
    def sign(x, poly):
        return (-1)**sum(x & m == m for m in poly)
    s, x = 0, node.live
    while True:
        if all(sign(x, q) == 1 for q in node.checks):
            s += sign(x, node.phase)
        if not x:
            return F(2)**(node.d-node.live.bit_count())*s
        x = (x-1) & node.live


def ledger(result):
    nodes, unused = result['stats']['nodes'], result['stats']['retired']
    assert result['allowance'] == nodes + unused
    assert len(result['trace']) == nodes
    assert all(1+total <= w for _, _, _, w, total, _ in result['trace'])


def algebra():
    rng = Random(6409)
    tested = converted = 0
    for n in range(3, 9):
        live = (1 << n)-1
        for _ in range(36):
            def random_row():
                return frozenset(m for m in range(1 << n)
                                 if m.bit_count() <= 4 and rng.randrange(10) == 0)
            raw = [random_row() for _ in range(rng.randint(1, 4))]
            phase = random_row()
            a = task(live, phase, raw, rng.randrange(-1, 4))
            truth = value(a)
            cut = rng.randint(1, live)
            b, c = split(a, cut)
            assert (value(b)+value(c))/2 == truth
            assert max(b.excess, c.excess) <= a.excess
            proposal = inline(a, Counter())
            if proposal is not None:
                assert value(proposal) == truth
                converted += 1
            # Invertible affine shear plus translation, row operations,
            # phase modulo checks and a redundant zero test.
            i, j = rng.sample(list(bitlist(live)), 2)
            def change(p):
                return substitute(p, i, {i, j, 0})
            alt = task(live, change(phase ^ raw[0]),
                       [change(raw[0])] + [change(q ^ raw[0]) for q in raw[1:]] + [set()], a.d)
            assert value(alt) == truth and alt.work == a.work
            r = compile_task(a)
            ledger(r)
            assert r['sign'][0] <= truth <= r['sign'][1]
            if not r['stats'].get('open'):
                assert r['radius'] <= F(1, 4)
            tested += 1
    print('Exhaustive values on', tested, 'random tasks with changes of basis, row operations, splits and intervals')
    print('Random substitution batches verified', converted)
    # All derivative-rank and final sum attempts remain bounded.
    stop = solve(*chain(8), cap=0, fallback=False)
    assert stop['stats']['rank stops'] and stop['label'] == 'NO'
    assert stop['interval'] == (0, F(1, 4)) and stop['stats']['open'] == 1
    unresolved = solve(*disjoint(8), cap=0, fallback=False)
    assert unresolved['label'] == 'UNRESOLVED' and unresolved['promise_label'] == 'NO'
    assert solve(*chain(4), variables=1)['label'] == 'UNRESOLVED'
    print('Resource stops verified')


def replay():
    labels, primary, stats = Counter(), Counter(), Counter()
    extra = Counter()
    for g, o in panel():
        r = solve(g, o)
        exact = reference(g, o)[0]
        label = 'YES' if exact >= F(2, 3) else 'NO' if exact <= F(1, 3) else 'GAP'
        assert r['interval'][0] <= exact <= r['interval'][1] and r['label'] == label
        assert r['primary_label'] in (label, 'UNRESOLVED')
        ledger(r)
        primary[r['primary_label']] += 1
        labels[r['label']] += 1
        stats.update(r['stats'])
        if 'fallback' in r:
            first = solve(g, o, fallback=False)
            assert first['interval'][0] <= exact <= first['interval'][1]
            extra['attempts'] += 1
            extra['sums'] += r.get('fallback_sums', 0)
            extra['rank tests'] += r.get('fallback_tests', 0)
    print('1650 simulations, primary', dict(primary), 'with bounded fallback', dict(labels))
    print('Primary totals', dict(stats))
    print('Separate fallback totals', dict(extra))


def circuits():
    for k in (4, 8, 16, 32):
        for flip in (False, True):
            g, o = chain(k, flip=flip)
            r = solve(g, o, fallback=False)
            ledger(r)
            p = (1 - (-1)**flip*(1 + F((1 << (k+1))-1, 1 << (2*k)))/2)/2
            assert r['interval'][0] <= p <= r['interval'][1]
            assert r['label'] == ('YES' if flip else 'NO')
            if k == 32:
                assert not r['stats'].get('quadratic sums')
                assert r['interval'] == ((F(3, 4), F(13, 16)) if flip else (F(3, 16), F(1, 4)))
            if not flip:
                print('Chain', k, 'interval', tuple(map(str, r['interval'])), 'work steps',
                      [(op, before, after) for op, _, _, before, after, _ in r['trace']], r['stats'])
    for k in (4, 8, 16):
        for flip in (False, True):
            g, o = three(k, flip)
            first = solve(g, o, grouped=False, fallback=False)
            assert first['label'] == 'UNRESOLVED'
            r = solve(g, o, fallback=False)
            ledger(r)
            p = (1 - (-1)**flip*(27 + 37*F(3, 4)**k)/64)/2
            assert r['interval'][0] <= p <= r['interval'][1]
            assert r['label'] == ('YES' if flip else 'NO')
            assert r['stats']['reuses'] == 62 and r['stats']['grouped'] == 1
            if not flip:
                print('Three pairs', k, 'single cut stopped, batch interval',
                      tuple(map(str, r['interval'])), r['stats'])
        g, o = three(k, mixed=True)
        r = solve(g, o, fallback=False)
        ledger(r)
        assert r['stats']['factor trials'] == 1 and r['stats']['reuses'] == 62
        p = (1-(27+37*F(3, 4)**k)/64)/2
        assert r['interval'][0] <= p <= r['interval'][1] and r['label'] == 'NO'
        print('Hidden guards', k, 'factor trials', r['stats']['factor trials'],
              'slice builds', r['stats']['slice builds'], 'reuses', r['stats']['reuses'])
        if k == 8:
            for mixed in (False, True):
                phase = inline(declare(forecast(*three(k, mixed=mixed))), Counter())
                stats = Counter()
                batch = _batch(phase, stats, factors=False)
                assert len(batch) == (0 if mixed else 64)
                print('Coordinate search alone, mixed', mixed, 'slices', len(batch),
                      'visits', stats['cover visits'])
    for n in (5, 6, 8):
        for alter in (False, True):
            for flip in (False, True):
                g, o = minors(n, flip, alter)
                r = solve(g, o, fallback=False)
                ledger(r)
                p = F(1, 4) if alter else F(0)
                if flip:
                    p = 1-p
                assert r['probability'] == p
                if n == 5:
                    assert reference(g, o)[0] == p
        print('Quadratic minors', n, 'both labels and perturbations matched')
    # Independent triples require a separate coordinate for every monomial.
    n = 10
    q = task((1 << (3*n))-1, (), [{7 << (3*i)} for i in range(n)], 0)
    assert not _batch(q, Counter())
    stopped = compile_task(q)
    assert stopped['stats']['open'] == 1
    ledger(stopped)
    print('Ten independent cubic checks, explicit open leaf as expected')


if __name__ == '__main__':
    algebra()
    replay()
    circuits()
