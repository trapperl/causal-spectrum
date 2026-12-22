"""Run python block_compiler_checks.py with the standard library."""
from collections import Counter
from fractions import Fraction as F
from random import Random
from statistics import median
from time import perf_counter

from bqp_experiment_v5 import reference, substitute
from block_compiler import Compiler, solve, split_tensor
from function_compiler import Unsupported
from joint_compiler import compile_plan, solve as adaptive, _triples
from joint_compiler_checks import panel
from joint_turns_checks import hidden_turns
from predictive_compiler import forecast
from projection_influence_checks import direct_sign


def chain(n, guarded=True, flip=False):
    # A uniformly random label in a mixed linear basis. The compiler receives
    # no descriptions of the pairs, linear transformation or guard.
    g, flag, aux, out = range(2*n, 2*n+4)
    gates = [('H', i) for i in range(2*n+guarded)]
    rng = Random(6464)
    for _ in range(8*n):
        gates.append(('CX', *rng.sample(range(2*n), 2)))
    for i in range(n):
        block = [('CCX', i, n+i, flag)]
        if i+1 < n:
            block.append(('CX', i+1, flag))
        if guarded:
            block.append(('CCX', g, flag, aux))
        gates += block+[('H', out+i+1), ('CCX', out+i+1, aux if guarded else flag, out)]
        gates += block[::-1]
    return gates+[('X', out)]*flip, out


def truth(n, p):
    return sum((-1)**sum(m & x == m for m in p) for x in range(1 << n))


def mix(rng, n, p):
    for _ in range(6*n):
        i, j = rng.sample(range(n), 2)
        p = substitute(p, 1 << i, {1 << i, 1 << j})
    return frozenset(p)


def algebra():
    rng = Random(90122)
    costs = Counter()
    for n in range(3, 11):
        for _ in range(35):
            p = frozenset(m for m in range(1 << n)
                          if m.bit_count() <= 3 and rng.randrange(5) == 0)
            v = (1 << n)-1
            engine = Compiler(width=rng.randint(2, 7), parity_probes=rng.choice([0, 50]))
            assert engine.count(v, p) == truth(n, p)
            costs.update(engine.stats)
    print('280 random signed counts against enumeration, splits', costs['splits'],
          'parity probes', costs['parity probes'], 'failed local searches',
          costs['unsuccessful searches'])
    for r in (2, 3, 4):
        n = 3*r
        v = (1 << n)-1
        for _ in range(18):
            terms = {7 << (3*i) for i in range(r)}
            terms.update(m for m in range(1 << n)
                         if m.bit_count() < 3 and rng.randrange(4) == 0)
            p = mix(rng, n, terms)
            groups = split_tensor(v, _triples(p), Counter())
            assert sorted(map(len, groups)) == [3]*r
            expected = truth(n, terms)
            for width in (4, 12):
                engine = Compiler(width=width)
                assert engine.count(v, p) == expected
    print('54 scrambled direct sums with extra linear and pair terms, two width settings')
    # Intrinsically inseparable five-dimensional form x0*(x1*x2+x3*x4).
    for _ in range(20):
        p = mix(rng, 5, {7, 25})
        assert len(split_tensor(31, _triples(p), Counter())) == 1
    print('20 scrambled indecomposable forms remained intact')


def blocks_only(gates, output):
    return solve(gates, output, preview=0)


def replay():
    examples = list(panel())
    expected = [reference(g, o)[0] for g, o in examples]
    aggregate, methods, chosen = Counter(), Counter(), Counter()
    for (g, o), exact in zip(examples, expected):
        a = solve(g, o)
        assert a['probability'] == exact
        methods[a['method']] += 1
        chosen.update(a['stats'])
        a = blocks_only(g, o)
        assert a['probability'] == exact
        aggregate.update(a['stats'])
        aggregate['inputs with hidden splits'] += a['stats'].get('hidden splits', 0) > 0
    print('Native simulation matches', len(examples), dict(methods))
    print('Combined work', chosen['work'], 'preview visits', chosen['preview calls'],
          'abandoned previews', chosen['preview declined'], 'matrix rows', chosen['matrix rows'])
    for key in ('inputs with hidden splits', 'work', 'matrix rows', 'decompositions', 'hidden splits', 'links',
                'search attempts', 'unsuccessful searches', 'parity probes', 'splits',
                'local assignments', 'local quadratic sums', 'edge entries', 'bag assignments'):
        print('Without preview', key, aggregate[key])
    timings = {method: [] for method in (solve, adaptive, blocks_only)}
    for trial in range(3):
        order = [solve, adaptive, blocks_only]
        for method in order[trial:]+order[:trial]:
            start = perf_counter()
            result = [method(g, o)['probability'] for g, o in examples]
            timings[method].append(perf_counter()-start)
            assert result == expected
    print('Median seconds for all 1650 inputs over three trials, adaptive',
          round(median(timings[adaptive]), 4), 'without preview', round(median(timings[blocks_only]), 4),
          'combined', round(median(timings[solve]), 4))
    for flip in (False, True):
        result = solve(*hidden_turns(flip))
        assert result['method'] == 'nested' and result['label'] == ('YES' if flip else 'NO')
    print('Both 22-test archives retained via nested route')


def family():
    for n in (2, 3, 4, 6, 8, 10, 12, 16, 18):
        passing = F((1 << (n+1))-1, 1 << (2*n))
        for flip in (False, True):
            g, o = chain(n, flip=flip)
            sign = (-1)**flip * (1+passing)/2
            result = solve(g, o, width=6, preview=0)
            assert result['probability'] == (1-sign)/2
            assert result['label'] == ('YES' if flip else 'NO')
            stats = result['stats']
            if n >= 3:
                assert stats['lifted cuts'] == 1 and stats['calls'] == 3
                assert stats['peak contracted'] <= 4
            if n <= 4:
                assert reference(g, o)[0] == result['probability']
                assert direct_sign(g, o) == sign
            if not flip:
                combined = solve(g, o)
                assert combined['probability'] == result['probability']
                print('Combined', n, combined['method'], 'work', combined['stats']['work'])
                print('Links', n, 'gates', len(g), 'matrix rows', stats['matrix rows'],
                      'first width', stats['peak bag'], 'contracted width',
                      stats['peak contracted'], 'work', stats['work'])
        if n in (4, 6, 8, 10):
            g, o = chain(n)
            try:
                old = compile_plan(forecast(g, o))
                assert old.sign() == (1+passing)/2
                print('Earlier adaptive planner', n, 'sums', old.evaluations,
                      'calls', old.stats['calls'])
            except Unsupported as exc:
                print('Earlier adaptive planner', n, 'declined', str(exc))
        if n in (4, 10):
            g, o = chain(n, guarded=False)
            a = solve(g, o, width=6, preview=0)
            assert a['probability'] == (1-passing)/2 and a['stats']['hidden splits'] == n-1
    g, o = chain(6)
    for limits in (dict(budget=5), dict(dimension=8)):
        assert solve(g, o, **limits)['label'] == 'UNRESOLVED'
    trial = solve(*chain(3), budget=462, preview=0)
    assert trial['stats']['abandoned trials'] == 1 and trial['probability'] == F(49, 256)
    print('Abandoned trial charged, final work', trial['stats']['work'], 'of 462')
    print('Budget and dimension exits verified')


if __name__ == '__main__':
    algebra()
    replay()
    family()
