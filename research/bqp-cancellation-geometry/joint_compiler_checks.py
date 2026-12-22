"""Run python joint_compiler_checks.py from this directory."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from random import Random

from bqp_experiment_v5 import bitlist, reference, substitute
from function_compiler_checks import random_nested
from joint_turns_checks import random_circuit, hidden_turns
from predictive_compiler_checks import split_pairs
from joint_compiler import (compile_plan, solve, shared_parity, _adaptive,
                            _cover, _triples, combine)
from predictive_compiler import forecast, solve as earlier


def panel():
    # Same random sequence and ordering as predictive_compiler_checks.replay.
    rng = Random(6464)
    for _ in range(150):
        yield random_nested(rng)
    for _ in range(500):
        yield random_circuit(rng, rng.randint(3, 5), rng.randint(1, 6),
                             rng.randrange(2), targets=1)
    rng = Random(121292)
    for _ in range(800):
        n = rng.randint(3, 6)
        g = []
        for _ in range(rng.randint(1, 32)):
            op, k = rng.choice([('H', 1), ('H', 1), ('CX', 2), ('CCX', 3), ('X', 1)])
            g.append((op, *rng.sample(range(n), k)))
        yield g, rng.randrange(n)
    for _ in range(200):
        yield random_circuit(rng, 4, rng.randint(2, 6), False, targets=2)


def replay():
    runs, work, labels = Counter(), Counter(), Counter()
    prices = []
    for i, (gates, out) in enumerate(panel()):
        ans = solve(gates, out)
        assert ans['probability'] == reference(gates, out)[0]
        runs[ans['method']] += 1
        program = ans['plan']
        assert ans['method'] in ('joint', 'direct', 'cover')
        p = program.source
        if p.evaluations > 256:
            assert ans['method'] == 'joint'
            prices.append((p.evaluations, program.evaluations))
            labels[ans['label']] += 1
            work.update(program.stats)
            print('Case', i, 'checks', len(p.checks), 'direct', p.evaluations,
                  'joint', program.evaluations, 'calls', program.stats['calls'], ans['label'])
    assert sum(runs.values()) == 1650 and len(prices) == 28
    print('1650 exact native comparisons', dict(runs))
    print('28 cases over previous budget', dict(labels))
    print('Direct price', sum(a for a, _ in prices), 'joint price', sum(b for _, b in prices),
          'maximum joint', max(b for _, b in prices))
    print('Discovery over these 28', dict(work))


def hidden_parity(k, flip=False):
    """No designated parity input. Each check expands into k individual ANDs."""
    flag, out = 2*k, 2*k+1
    g = [('H', q) for q in range(2*k)]
    for i in range(k):
        block = [('CCX', j, k+i, flag) for j in range(k)]
        mask = out+i+1
        g += block+[('H', mask), ('CCX', mask, flag, out)]+block[::-1]
    return g+[('X', out)]*flip, out


def scaling():
    for k in (2, 4, 8, 16, 32, 64):
        for flip in (False, True):
            g, o = hidden_parity(k, flip)
            answer = solve(g, o, budget=2)
            program = answer['plan']
            p = program.source
            assert p.evaluations == 1 << k
            assert program.evaluations == 1 and program.stats['parity'] == 1
            assert program.sign() == (-1)**flip*(F(1, 2)+F(1, 2 << k))
            assert answer['label'] == ('YES' if flip else 'NO')
            live, poly = combine(p)
            assert shared_parity(_triples(poly)).bit_count() == k
            if k <= 4:
                assert answer['probability'] == reference(g, o)[0]
                assert p.sign() == program.sign()
            if not flip:
                print('Hidden parity', k, 'gates', len(g), 'direct', p.evaluations,
                      'joint', program.evaluations, 'joint variables', live.bit_count())


def disjoint(k):
    # k identical but independent triples. Each has signed sum 6 over 8 labels.
    flag, out = 2*k, 2*k+1
    g = [('H', i) for i in range(2*k)]
    for i in range(k):
        step = ('CCX', 2*i, 2*i+1, flag)
        g += [step, ('H', out+1+i), ('CCX', out+1+i, flag, out), step]
    return g, out


def algebra():
    rng = Random(53021)
    checked = 0
    for n in range(3, 9):
        for _ in range(70):
            p = frozenset(m for m in range(1 << n)
                          if m.bit_count() <= 3 and rng.randrange(3) == 0)
            t = _triples(p)
            if t:
                # Exhaustively compare all nonzero parities with the 7-candidate rule.
                choices = []
                for parity in range(1, 1 << n):
                    x = parity & -parity
                    repl = set(bitlist(parity ^ x))
                    if all(not _triples(substitute(p, x, repl | c)) for c in (set(), {0})):
                        choices.append(parity)
                cut = shared_parity(t)
                assert (cut in choices) if choices else (cut == 0)
                checked += 1
                # Independently check the bounded coordinate search.
                d = rng.randint(0, 3)
                result = _cover(t, d, Counter())
                valid = any(all(m & sum(bits) for m in t)
                            for bits in combinations(bitlist((1 << n)-1), d))
                assert (result is not None) == valid
            exact = sum((-1)**sum(x & m == m for m in p) for x in range(1 << n))
            assert _adaptive((1 << n)-1, p, Counter(), 10000).value() == exact
    print('420 cubic sums verified by complete enumeration, parity and cover checks', checked)
    for k in (4, 16, 64):
        p = forecast(*disjoint(k))
        a = compile_plan(p)
        assert a.sign() == F(3, 4)**k and a.evaluations == k
        print('Independent checks', k, 'direct', p.evaluations, 'joint', a.evaluations)
    # Exercise the guaranteed coordinate fallback with adaptive search disabled.
    p = forecast(*hidden_parity(3))
    assert compile_plan(p, budget=8, calls=0).sign() == p.sign()
    g, o = hidden_parity(4)
    # Enforce a one-bit common factor by preparing only the first z wire.
    g = [gate for gate in g if gate[0] != 'H' or gate[1] not in (1, 2, 3)]
    p = forecast(g, o)
    a = compile_plan(p, budget=2, calls=0)
    assert a.route == 'cover' and a.sign() == p.sign()
    print('Static cover fallback verified')


def previous_families():
    for r in (4, 16, 64):
        p = forecast(*split_pairs(r))
        a = compile_plan(p)
        assert a.sign() == p.sign() == (F(3, 4)+F(1, 4 << r))**2
        print('Previous split pairs', r, 'direct', p.evaluations, 'joint', a.evaluations)
    for on in (False, True):
        r = solve(*hidden_turns(on))
        assert r['label'] == ('YES' if on else 'NO')
        print('Previous archive', on, r['method'], r['label'])


def timing():
    from statistics import median
    from time import perf_counter
    cases = [(g, o) for g, o in panel() if forecast(g, o).evaluations > 256]
    assert len(cases) == 28
    expected = [reference(g, o)[0] for g, o in cases]
    old, new = [], []
    for i in range(10):
        methods = [(earlier, old), (solve, new)]
        for method, samples in (methods if i%2 == 0 else methods[::-1]):
            start = perf_counter()
            values = [method(g, o)['probability'] for g, o in cases]
            samples.append(perf_counter()-start)
            assert values == expected
    print('Median seconds per batch of 28 over 10 alternating trials',
          'previous', round(median(old), 5), 'joint', round(median(new), 5))


if __name__ == '__main__':
    algebra()
    replay()
    scaling()
    previous_families()
    timing()
