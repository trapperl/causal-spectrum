"""Run python rewrite_compiler_checks.py. No optional dependencies."""
from collections import Counter
from fractions import Fraction as F
from random import Random

from bqp_experiment_v5 import reference
from function_compiler import solve as original
from function_compiler_checks import random_nested
from joint_turns_checks import random_circuit, hidden_turns
from rewrite_compiler import compile_paths, PathProgram, Unsupported, solve


def panel():
    rng = Random(6464)
    for _ in range(150):
        gates, out = random_nested(rng)
        result = solve(gates, out)
        assert not isinstance(result['program'], PathProgram)
        assert result['probability'] == reference(gates, out)[0]
    print('150 nested cases retained, exact against native simulation')
    counts = Counter()
    for _ in range(500):
        g, o = random_circuit(rng, rng.randint(3, 5), rng.randint(1, 6),
                              rng.randrange(2), targets=1)
        old = original(g, o)
        counts[old.get('reason', 'original')] += 1
        result = solve(g, o)
        p = reference(g, o)[0]
        assert result['probability'] == p
        assert result['label'] == ('YES' if p >= F(2, 3) else 'NO' if p <= F(1, 3) else 'GAP')
        program = result['program']
        if isinstance(program, PathProgram):
            assert 'probability' not in old
            counts['recovered'] += 1
            counts['recovered '+result['label']] += 1
            counts['no final nodes'] += not program.table
            counts['peak allocated'] = max(counts['peak allocated'], program.allocated)
            counts['peak final'] = max(counts['peak final'], len(program.table))
            assert compile_paths(g, o, reduce=False, reorder=False).sign() == 1-2*p
        else:
            assert old['probability'] == p
    assert counts['original'] == 84 and counts['unrestored permutation before H'] == 414
    assert counts['unmatched outer supports'] == 2 and counts['recovered'] == 416
    print('Original 500 cases, exact against native simulation', dict(counts))


def general():
    rng = Random(121292)
    stats = Counter()
    for _ in range(800):
        n = rng.randint(3, 6)
        g = []
        for _ in range(rng.randint(1, 32)):
            op, k = rng.choice([('H', 1), ('H', 1), ('CX', 2), ('CCX', 3), ('X', 1)])
            g.append((op, *rng.sample(range(n), k)))
        o = rng.randrange(n)
        p = reference(g, o)[0]
        prog = compile_paths(g, o, masks=False)
        assert prog.sign() == 1-2*p
        assert solve(g, o)['probability'] == p
        stats['ordinary'] += 1
        stats['ordinary nontrivial probability'] += 0 < p < 1
    for _ in range(200):
        g, o = random_circuit(rng, 4, rng.randint(2, 6), False, targets=2)
        p = reference(g, o)[0]
        assert solve(g, o)['probability'] == p
        assert compile_paths(g, o, masks=False).sign() == 1-2*p
        stats['two possible accumulators'] += 1
    print('Additional native simulation checks', dict(stats))
    for on in (False, True):
        result = solve(*hidden_turns(on))
        assert result['label'] == ('YES' if on else 'NO')
        assert not isinstance(result['program'], PathProgram)
    print('Both 22-test results retained on nested route')
    for g, o, sign in [([], 2, 1), ([('X', 9)], 9, -1),
                       ([('H', 0)], 0, 0), ([('H', 0), ('H', 0)], 0, 1)]:
        assert compile_paths(g, o, masks=False).sign() == sign
    assert solve([('H', 0)], nodes=2)['label'] == 'UNRESOLVED'


def guarded(r, flip=False):
    """Paired quadratic phase under two guards. Start with separated pairs."""
    n = 2*r+2
    u, v, minus, out = range(n, n+4)
    h = [('H', i) for i in range(n)]
    separated = h[:2]+h[2::2]+h[3::2]
    f = [('CCX', i, i+1, u) for i in range(2, n, 2)]+[('CCX', 0, 1, v)]
    gates = separated+[('X', minus), ('H', minus)]+f+[('CCX', u, v, minus)]+f[::-1]+h
    for i in range(n):
        gates += [('H', out+i+1), ('CCX', out+i+1, i, out)]
    return gates+[('X', out)]*flip, out


def scaling():
    for r in (1, 2, 4, 8, 16, 32, 64):
        expected = (F(3, 4)+F(1, 4 << r))**2
        for flip in (False, True):
            gates, out = guarded(r, flip)
            assert original(gates, out)['label'] == 'UNRESOLVED'
            result = solve(gates, out)
            prog = result['program']
            assert isinstance(prog, PathProgram) and prog.masked
            assert prog.sign() == (-1)**flip * expected
            assert result['label'] == ('YES' if flip else 'NO')
            assert prog.path_bits == 8*r+10 and prog.remaining == 2*r+4
            assert prog.forced == 4*r+5 and prog.interference == 2*r and prog.free == 1
            if r <= 2:
                assert reference(gates, out)[0] == result['probability']
            if r <= 4:
                assert compile_paths(gates, out, reorder=False).sign() == prog.sign()
            if not flip:
                print('Pairs', r, 'native gates', len(gates), 'path bits', prog.path_bits,
                      'remaining', prog.remaining, 'allocated', prog.allocated,
                      'final nodes', len(prog.table))
    g, o = guarded(8)
    try:
        compile_paths(g, o, reorder=False, nodes=100000)
    except Unsupported as exc:
        assert str(exc) == 'predicate node cap'
    else:
        raise AssertionError('expected unsorted layout to exceed node budget')
    print('8 pairs, original order exhausted 100000 nodes, reordered fit')


if __name__ == '__main__':
    panel()
    general()
    scaling()
