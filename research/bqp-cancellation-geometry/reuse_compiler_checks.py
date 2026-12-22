"""Run with python reuse_compiler_checks.py and assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from random import Random

from block_compiler import solve as old, split_tensor
from bqp_experiment_v5 import bitlist, reference
from function_compiler import Unsupported
from joint_compiler import _triples
from joint_compiler_checks import panel
from joint_turns_checks import hidden_turns
from predictive_compiler import forecast, _rank
from reuse_compiler import (Translations, compile_sum, compile_circuit, decide,
                            decision_pass, declaration, shifted, solve, width_bounds)


def path(n, guard=True, flip=False):
    """Even length. Add the first half of the input into the second half."""
    assert n >= 4 and not n % 2
    g, flag, aux, out = range(n, n+4)
    gates = [('H', g)] if guard else []
    for i in range(n):
        gates.append(('H', i))
        if i >= n//2:
            gates.append(('CX', i-n//2, i))
        if i:
            block = [('CCX', i-1, i, flag)]
            if guard:
                block.append(('CCX', g, flag, aux))
            gates += block + [('H', out+i), ('CCX', out+i, aux if guard else flag, out)]
            gates += block[::-1]
    return gates + [('X', out)]*flip, out


def dense(n, seed=1729):
    """Return the gates plus the alternating matrices for independent checks."""
    g, flag, aux, out = range(n, n+4)
    gates = [('H', i) for i in range(n+1)]
    rng, matrices = Random(seed), []
    for i in range(n):
        block = [('CCX', a, b, flag) for a in range(n) for b in range(a) if rng.randrange(2)]
        rows = [0]*n
        for _, a, b, _ in block:
            rows[a] |= 1 << b
            rows[b] |= 1 << a
        matrices.append(rows)
        block.append(('CCX', g, flag, aux))
        gates += block + [('H', out+i+1), ('CCX', out+i+1, aux, out)] + block[::-1]
    return gates, out, matrices


def evaluate(p, value):
    return sum((m & value) == m for m in p) & 1


def algebra():
    rng = Random(6464)
    checks = 0
    for n in range(1, 9):
        v = (1 << n)-1
        for _ in range(32):
            p = frozenset(m for m in range(v+1) if m.bit_count() <= 3 and rng.randrange(4) == 0)
            truth = [evaluate(p, z) for z in range(v+1)]
            order = rng.sample(list(bitlist(v)), n)
            stats = Counter()
            program = compile_sum(v, p, order, stats=stats)
            assert program.count() == sum((-1)**x for x in truth)
            assert compile_sum(v, p, order, translate=False).count() == program.count()
            assert stats['probes'] == stats['functions'] + stats['hits'] + stats['zero proofs']
            assert stats['probes'] == 1 + 2*sum(len(layer) for _, layer in program.code)
            bounds = width_bounds(v, p, order)
            prefix = 0
            for depth, width in enumerate(bounds):
                # Independent test of the projected period space at each cut.
                tail = v ^ prefix
                good = {a & prefix for a in range(v+1)
                        if all((truth[x] ^ truth[x ^ a]) ==
                               (truth[x & prefix] ^ truth[(x & prefix) ^ a])
                               for x in range(v+1))}
                assert (1 << width)*len(good) == 1 << depth
                if depth < len(program.code):
                    assert len(program.code[depth][1]) <= 1 << width
                elif depth == len(program.code):
                    assert len(program.leaves) <= 1 << width
                if depth < n:
                    prefix |= order[depth]
            norm = Translations(v, frozenset(_triples(p)))
            key, sign, shift = norm.normalize(p)
            cancels = any(all(truth[x] != truth[x ^ a] for x in range(v+1))
                          for a in range(v+1))
            assert (not sign) == cancels
            for a in range(v+1):
                q = shifted(p, a) ^ ({0} if a & 1 else set())
                k, s, u = norm.normalize(q)
                assert k == key and s == sign*(-1)**(a & 1)
                if s:
                    assert shifted(q, u) == (k ^ ({0} if s < 0 else set()))
                else:
                    assert shifted(q, u) == q ^ {0}
                checks += 1
    print('256 polynomials, all cuts and counts, translation witnesses', checks)
    # Same cubic, distinct orbits. Two representatives can have the same sum.
    norm = Translations(7, frozenset({7}))
    assert norm.normalize(frozenset({7, 1}))[0] != norm.normalize(frozenset({7, 2}))[0]


def replay():
    methods, stats, guard = Counter(), Counter(), 0
    for gates, out in panel():
        p = reference(gates, out)[0]
        r = solve(gates, out, probes=512)
        assert r['probability'] == p
        methods[r['method']] += 1
        if 'reuse_stats' in r:
            assert r['reuse_stats']['probes'] == 512 and not r['reuse_stats']['certified']
        else:
            assert r['stats'].get('probes', 0) <= r['program'].probe_bound
        stats.update(r.get('reuse_stats', r['stats']))
        d = decision_pass(gates, out)
        if d:
            guard += 1
            assert d['interval'][0] <= p <= d['interval'][1]
    print('1650 exact probabilities at 512 probes per input', dict(methods))
    print('All attempts including stops', {k: stats[k] for k in
          ('orders', 'certified', 'probes', 'functions', 'hits', 'zero proofs')})
    print('Independent decision pass intervals verified', guard)
    for f in (False, True):
        r = decide(*hidden_turns(f))
        assert r['label'] == ('YES' if f else 'NO')
    print('Both archived 22-test labels retained')


def scaling():
    for n in (4, 6, 8, 12, 16, 32, 64):
        a, b = 1, 2
        for _ in range(n):
            a, b = b, a+b
        for flip in (False, True):
            g, o = path(n, flip=flip)
            p = F((1 << n)-a, 4 << n)
            if flip:
                p = 1-p
            stats = Counter()
            ir = compile_circuit(g, o, stats=stats)
            assert ir.probability() == p and ir.probability() == p
            assert stats['peak'] <= 4 and max(ir.bounds) <= 4
            assert stats['probes'] <= ir.probe_bound
            decision = decide(g, o, probes=0, fallback=False)
            assert decision['method'] == 'guard'
            assert decision['interval'][0] <= p <= decision['interval'][1]
            if n <= 6:
                assert reference(g, o)[0] == p
            if not flip:
                print('Guarded path', n, 'gates', len(g), 'peak', stats['peak'],
                      'functions', stats['functions'], 'probes', stats['probes'],
                      'certified bound', ir.probe_bound)
                if n <= 12:
                    stats = Counter()
                    literal = compile_sum(*declaration(forecast(g, o, reorder=False)),
                                          translate=False, probes=50000, stats=stats)
                    assert literal.count() == ir.body.count()
                    assert stats['peak'] >= 1 << (n//2)
                    print('Same order without translation or zero proofs, peak', stats['peak'])
                if n in (16, 32):
                    r = old(g, o)
                    if 'probability' in r:
                        assert r['probability'] == p
                    print('Earlier default solver', n, r['label'], r.get('reason', ''))
        g, o = path(n, guard=False)
        r = solve(g, o, fallback=False)
        assert r['probability'] == F((1 << n)-a, 2 << n)
        assert r['stats']['peak'] <= 2
        if n <= 16:
            v, poly, order = declaration(forecast(g, o, reorder=False))
            assert len(split_tensor(v, _triples(poly), Counter())) == 1
    print('Unguarded path peak at most two, one cubic summand verified through 16')
    assert solve(*path(8), probes=1, fallback=False)['label'] == 'UNRESOLVED'
    assert solve(*path(8), probes=1)['probability'] == F(201, 1024)
    assert decision_pass([('H', 0), ('H', 0)], 0) is None
    assert decision_pass([('H', 0), ('H', 0), ('H', 1), ('CCX', 0, 1, 2)], 2) is None
    print('Budget stop, fallback and fresh-input checks passed')


def stress():
    for n in (5, 8, 10, 12):
        gates, out, matrices = dense(n)
        first, second = n, n
        passing = 0
        for v in range(1 << n):
            if all(sum((row & (b-1) & v).bit_count() for b, row in zip(bitlist((1<<n)-1), mat)
                       if v & b) % 2 == 0 for mat in matrices):
                passing += 1
            if not v:
                continue
            combo = [0]*n
            columns = []
            for i, mat in enumerate(matrices):
                if v >> i & 1:
                    combo = [x ^ y for x, y in zip(combo, mat)]
                columns.append(sum(((row & v).bit_count() & 1) << j for j, row in enumerate(mat)))
            first = min(first, _rank(combo))
            second = min(second, _rank(columns))
        p = F((1 << n)-passing, 4 << n)
        if n == 5:
            assert reference(gates, out)[0] == p
        r = solve(gates, out, probes=1024, fallback=False)
        if 'probability' in r:
            assert r['probability'] == p
        for flip in (False, True):
            d = decide(gates + [('X', out)]*flip, out, probes=0, fallback=False)
            assert d['label'] == ('YES' if flip else 'NO')
            assert d['interval'][0] <= (1-p if flip else p) <= d['interval'][1]
        print('Dense', n, 'minimum ranks', first, second, 'exact at 1024 probes',
              r['label'], 'decision pass both signs verified')


if __name__ == '__main__':
    algebra()
    replay()
    scaling()
    stress()
