"""Run python history_balance_checks.py with assertions enabled."""
from collections import Counter
from fractions import Fraction as F
from random import Random

from bqp_experiment_v5 import bitlist, parity, reference
from history_balance import condition, coefficient, declare, joint, solve
from joint_compiler_checks import panel
from parity_sets import _span


def coherent(n, guard=False, flip=False):
    """Bilinear or guarded input phase, then a quadratic Fourier readout."""
    g, out = 2*n, 2*n+1
    gates = [('H', i) for i in range(2*n+guard)]
    for i in range(n):
        for j in ([i] if guard else range(n)):
            a, b = 2*i, 2*j+1
            gates.extend([('H', b), ('CCX', g, a, b) if guard else ('CX', a, b), ('H', b)])
    gates += [('H', i) for i in range(2*n)]
    gates += [('CCX', 2*i, 2*i+1, out) for i in range(n)]
    return gates+[('X', out)]*flip, out


def spread(n, flip=False, source=None):
    """Copy any source output into a fresh target with n vanishing contributions."""
    gates, start = [], 0
    if source:
        gs, o = source
        gates.extend(gs)
        start = 1+max([o]+[q for op, *qs in gs for q in qs])
    out = start+3*n
    if source:
        gates.append(('CX', o, out))
    gates += [('H', i) for i in range(start, out)]
    for j in range(n):
        a, b, g = [start+3*j+r for r in range(3)]
        gates += [('H', b), ('CCX', g, a, b), ('H', b), ('H', a),
                  ('CCX', a, b, out), ('CX', a, out)]
    return gates+[('X', out)]*flip, out


def exclusive(n, flip=False):
    out = 5*n
    gates = []
    for i in range(n):
        a,b,g,h,c=range(5*i,5*i+5)
        gates += [('H',g),('H',h),('H',c),('CCX',g,c,a),('CCX',h,c,b),('CX',h,b),('CCX',a,b,out)]
    return gates+[('X',out)]*flip,out


def gated_loss(n, flip=False):
    gates, source = exclusive(n)
    for j in range(3):
        a = source+1+4*j
        gates.extend([('H',a),('H',a+1),('H',a+2),('CCX',a,a+1,a+3),
                      ('CCX',a+3,a+2,source),('CX',a,source)])
    x,y,z,temp,flag,out = range(source+13, source+19)
    gates = [('H',x),('H',y),('H',z)] + gates
    gates += [('CCX',y,z,temp),('CX',x,flag),('CX',temp,flag),
              ('CCX',x,temp,flag),('CCX',flag,source,out)]
    return gates+[('X',out)]*flip, out


def scale_checks():
    for n in (1, 3, 5, 32):
        args = exclusive(n)
        answer = solve(*args)
        assert answer['probability'] == 0
        assert answer['stats']['quadratic sums'] == 2*n
        if n < 6:
            slow = solve(*args, separate=False)
            assert slow['stats']['quadratic sums'] == 2*3**(n-1)
            assert slow['probability'] == 0
    for flip in (False, True):
        args = gated_loss(32, flip)
        before = condition(*args, sums=0, ratio_bits=0)
        result = condition(*args, sums=0, ratio_bits=3)
        assert before['label'] == 'UNRESOLVED'
        assert result['label'] == ('YES' if flip else 'NO')
        assert result['reports'][0][1]['bound'] == F(1, 27)
        assert result['reports'][0][1]['stats']['unread factors'] == 32
        expected = 1-F(315, 1024) if flip else F(315, 1024)
        assert result['interval'][0] <= expected <= result['interval'][1]
        assert condition(*args)['interval'] == (expected, expected)
        print('Amplified decision', result)


def value(poly, x):
    return sum(x & m == m for m in poly) & 1


def spectrum(history):
    return [coefficient(history, u) for u in _span(tuple(bitlist(history.internal)))]


def identities():
    rng = Random(1718)
    tests = twists = slices = 0
    for _ in range(120):
        gates = []
        for _ in range(rng.randrange(2, 10)):
            op, k = rng.choice([('H', 1), ('X', 1), ('CX', 2), ('CCX', 3)])
            gates.append((op, *rng.sample(range(3), k)))
        o = rng.randrange(3)
        hist = declare(gates, o)
        if hist.paths.bit_count() > 8:
            continue
        shifts = list(_span(tuple(bitlist(hist.internal))))
        coeffs = spectrum(hist)
        assert sum(coeffs) == 1-2*reference(gates, o)[0]
        assert solve(gates, o)['probability'] == reference(gates, o)[0]
        signs = []
        for t in shifts:
            amplitudes = Counter()
            for y in range(hist.paths+1):
                z = y & ~hist.internal
                amplitudes[z] += (-1)**(value(hist.phase, y)+parity(t & y))
            assert sum(a*a for a in amplitudes.values()) == hist.paths+1
            s = F(sum((-1)**parity(z & hist.output)*a*a for z, a in amplitudes.items()),
                  hist.paths+1)
            signs.append(s)
            assert sum((-1)**parity(u & t)*c for u, c in zip(shifts, coeffs)) == s
            twists += 1
        assert sum(c*c for c in coeffs) == sum(s*s for s in signs)/len(shifts)
        # Test arbitrary path/shift parity partitions by direct enumeration.
        live = hist.paths | hist.shifts
        p = joint(hist)
        for _ in range(3):
            forms = [live & rng.getrandbits(live.bit_length()) for _ in range(3)]
            alpha = live & rng.getrandbits(live.bit_length())
            contributions = Counter()
            for x in _span(tuple(bitlist(live))):
                cell = tuple(parity(x & a) for a in forms)
                contributions[cell] += (-1)**(value(p, x)+parity(alpha & x))
            assert sum(c*c for c in contributions.values()) <= (hist.paths+1)**2
            slices += 1
        tests += 1
    print(tests, 'small circuits,', twists, 'twisted signs and', slices, 'joint parity partitions verified')


def families():
    for n in (1, 3, 5, 33):
        for guard in (False, True):
            for flip in (False, True):
                gates, o = coherent(n, guard, flip)
                r = solve(gates, o)
                p = (1-F(1, 2**n))/4 if guard else F(1, 4)
                if flip:
                    p = 1-p
                assert r['probability'] == p and r['d'] == 2*n+1
                if guard:
                    assert r['stats']['root variation'] == 2*n
                    assert r['stats']['quadratic sums'] == 2
                else:
                    assert r['cells'] == [(2*n-2, 2*n, 4*n-2)]
                    assert r['stats']['quadratic sums'] == 1
                if n <= 5:
                    assert reference(gates, o)[0] == p
                if n <= 3:
                    c = spectrum(declare(gates, o))
                    assert sum(bool(x) for x in c) == 2**(2*n if guard else 2*n-2)
                    if not guard:
                        assert {abs(x) for x in c if x} == {F(1, 2**n)}
                if n == 33 and not flip:
                    print('Guard' if guard else 'Bilinear', len(gates), 'gates', r)
    for n in (1, 3, 8, 64):
        for flip in (False, True):
            g, o = spread(n, flip)
            ans = solve(g, o)
            assert ans['probability'] == int(flip)
            assert ans['stats']['joint residual exponent'] == 0
            if n <= 8:
                values = Counter(spectrum(declare(g, o)))
                assert values == Counter({0: 2**n, F((-1)**flip, 2**n): 2**n})
                strict = solve(g, o, pair=False, depth=0)
                assert strict['stats']['flat cells'] == 2**n
            elif not flip:
                print('Spread', n, 'blocks', ans)
    assert solve(*spread(64), pair=False, depth=0, nodes=12)['label'] == 'UNRESOLVED'
    assert solve(*spread(3), sums=0)['label'] == 'UNRESOLVED'
    for source in (coherent(1), coherent(1, True, True), ([('H', 0)], 0), ([], 0)):
        before = [x for x in spectrum(declare(*source)) if x]
        after = [x for x in spectrum(declare(*spread(3, source=source))) if x]
        assert Counter(after) == Counter([x/8 for x in before]*8)
        assert solve(*spread(3, source=source))['probability'] == reference(*source)[0]
    print('Four source spectra replicated and rescaled exactly, caps checked')


def replay():
    counts = Counter()
    stats = Counter()
    for i, (g, o) in enumerate(panel()):
        result = solve(g, o, nodes=64)
        counts[result['label']] += 1
        stats.update(result['stats'])
        expected = reference(g, o)[0]
        if result['label'] != 'UNRESOLVED':
            assert result['probability'] == expected
            assert result['label'] == ('NO' if expected <= F(1, 3) else
                                       'YES' if expected >= F(2, 3) else 'GAP')
        else:
            assert F(1, 3) < expected < F(2, 3)
        if i % 11 == 0:
            lo, hi = condition(g, o, bits=2, nodes=4, ratio_bits=5)['interval']
            assert lo <= reference(g, o)[0] <= hi
        if i == 779:
            tight = solve(g, o, depth=0, pair=False, nodes=2)
            assert tight['probability'] == reference(g, o)[0] == 1
            assert tight['stats']['pending skipped at saturation'] == 1
            print('Saturation stopped early on panel index', i, tight)
    assert sum(counts.values()) == 1650 and counts['UNRESOLVED'] == 86
    print('Standalone panel, 64-cell cap, exact where returned', dict(counts))
    print('All 86 abstentions inside the gap by direct simulation, 150 conditional intervals verified')
    print('Total attempted cells', stats['nodes'], 'quadratic sums', stats['quadratic sums'])


if __name__ == '__main__':
    identities()
    families()
    scale_checks()
    replay()
