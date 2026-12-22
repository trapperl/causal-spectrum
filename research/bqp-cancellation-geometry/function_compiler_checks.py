"""Reproduce with python function_compiler_checks.py in this directory."""
from collections import Counter
from fractions import Fraction as F
from random import Random

from bqp_experiment_v5 import reference
from function_compiler import compile_circuit, solve
from influence_space_checks import transfer
from joint_turns_checks import hidden_turns, random_circuit
from projection_influence_checks import direct_sign


def zero_mark(bits, flag, scratch):
    """Toggle flag on a zero word, restoring clean scratch."""
    xs = [('X', q) for q in bits]
    prep, a = [], bits[0]
    for i, b in enumerate(bits[1:-1]):
        prep.append(('CCX', a, b, scratch[i]))
        a = scratch[i]
    toggle = ('CX', a, flag) if len(bits) == 1 else ('CCX', a, bits[-1], flag)
    return xs+prep+[toggle]+prep[::-1]+xs


def emit(frames, out, mask, initial=(), flip=False):
    # Only change the part of the frame that differs between adjacent tests.
    gates = list(initial)
    previous = []
    for frame, flag in frames:
        i = 0
        while i < min(len(previous), len(frame)) and previous[i] == frame[i]:
            i += 1
        gates.extend(reversed(previous[i:]))
        gates.extend(frame[i:])
        gates.extend([('H', mask), ('CCX', flag, mask, out)])
        mask += 1
        previous = frame
    if flip:
        gates.append(('X', out))
    return gates, out


def pair(d, on):
    K, j, count = transfer(d)
    w = 2*(K.bit_length()-1)
    links = [list(range(i*w, (i+1)*w)) for i in range(d)]
    tail = list(range(w*d, w*d+4))
    scratch = list(range(w*d+4, w*d+4+w))
    flag, active, helper, minus, out = range(scratch[-1]+1, scratch[-1]+6)

    def block(q, n, parent, final):
        h = [('H', x) for x in q]
        mark = zero_mark(q, flag, scratch)
        pred = [] if parent is None else (
            (zero_mark(parent, active, scratch)+[('X', active)] if parent else [])
            + [('CCX', flag, active, helper)])
        target = flag if parent is None else helper
        prefix, result = [], []
        for i in range(1, n+1):
            m = h+mark if i % 2 else mark+[('X', flag)]
            result.append((prefix+m+pred, target))
            prefix.extend(m+[('CX', flag, minus)]+m[::-1])
        if final:
            result.append((mark+pred, target))
        return result

    forward = []
    for i, link in enumerate(links):
        forward.extend(block(link, j, links[i-1] if i else None, True))
    mid = block(tail, 12, links[-1] if on else [], False)
    gates, out = emit(forward+mid+forward[::-1], out, out+1,
                      [('X', minus), ('H', minus)])
    r = 1-F(1, K*K)
    a, b = F(1), r
    for _ in range(2, j+1):
        a, b = b, r*(2*b-a)
    R = r**j-b*b
    turn = F(-92753859375, 137438953472) if on else F(1)
    return gates, out, count, R, turn


def hidden():
    for on in (False, True):
        gates, out = hidden_turns(on)
        prog = compile_circuit(gates, out)
        assert prog.sign() == direct_sign(gates, out)
        print("Archive", prog.tests, "turn", on, "widths", prog.widths, "sign", prog.sign())
    for d in (1, 2, 4, 8):
        for on in (False, True):
            gates, out, count, R, turn = pair(d, on)
            result = solve(gates, out)
            assert result['label'] == ('YES' if on else 'NO'), result.get('reason')
            prog = result['program']
            assert prog.tests == count and prog.sign() == R**d*turn
            assert len(prog.matrices) == d+int(on)
            if on:
                assert prog.matrices[0] == ((0, R),)
                assert all(mat == ((1, 0), (0, R)) for mat in prog.matrices[1:-1])
                assert prog.matrices[-1] == ((1,), (turn,))
            print("Links", d, "turn", on, "gates", len(gates), "tests", count,
                  "widths", prog.widths, "classes", max(map(len, prog.matrices)),
                  "nodes", prog.nodes, "sign", round(float(prog.sign()), 8))


def random_nested(rng):
    n = rng.randint(2, 4)
    flag, out = n, n+2
    arms = []
    for i in range(n):
        tests = []
        for _ in range(1 if i == n-1 else 2):
            # A prepared local measurement, conditional on either value of
            # its parent. Distinct left and right arms are allowed.
            frame = [('H', i)]
            if rng.randrange(2):
                frame.append(('X', i))
            if i:
                if rng.randrange(2):
                    frame.append(('X', i-1))
                frame.append(('CCX', i-1, i, flag))
                if rng.randrange(2):
                    frame.append(('X', flag))
                tests.append((frame, flag))
            else:
                tests.append((frame, i))
        arms.append(tests)
    frames = [t[0] for t in arms]+[t[1] for t in reversed(arms[:-1])]
    gates, out = emit(frames, out, out+1, flip=rng.randrange(2))
    wiring = list(range(out+2*len(frames)+2))
    rng.shuffle(wiring)
    return [(op, *(wiring[q] for q in qs)) for op, *qs in gates], wiring[out]


def equality(n):
    # Each parent value rejects a different child value.
    x, y = list(range(0, 2*n, 2)), list(range(1, 2*n, 2))
    z, work = list(range(2*n, 3*n)), list(range(3*n, 4*n))
    flag, out = 4*n, 4*n+1
    arm = [('H', i) for i in x]+zero_mark(x, flag, work)
    middle = [('H', i) for i in y]
    for a, b, c in zip(x, y, z):
        middle.extend([('CX', a, c), ('CX', b, c)])
    middle.extend(zero_mark(z, flag, work))
    return emit([(arm, flag), (middle, flag), (arm, flag)], out, out+1)


def checks():
    rng = Random(6464)
    for _ in range(150):
        gates, out = random_nested(rng)
        ans = solve(gates, out)
        assert ans['probability'] == reference(gates, out)[0]
        assert ans['probability'] == solve(gates, out, fold=False)['probability']
    print("150 randomly wired nested cases matched full native simulation")
    stats = Counter()
    for _ in range(500):
        g, o = random_circuit(rng, rng.randint(3, 5), rng.randint(1, 6),
                              rng.randrange(2), targets=1)
        ans = solve(g, o)
        if 'probability' in ans:
            assert ans['probability'] == reference(g, o)[0]
            stats['exact'] += 1
        else:
            stats[ans['reason']] += 1
    print("500 unstructured private-mask cases", dict(stats))
    for n in (2, 3, 4, 5, 6, 7, 16, 32, 64):
        gates, out = equality(n)
        result = solve(gates, out)
        prog = result['program']
        assert prog.factors == (1-F(1, 1 << n),)*2 and not prog.matrices
        assert prog.sign() == (1-F(1, 1 << n))**2
        raw = solve(gates, out, fold=False)
        if n <= 6:
            assert len(raw['program'].matrices[-1]) == 1 << n
            assert raw['probability'] == result['probability']
        elif n == 7:
            assert raw['reason'] == 'interface class cap'
        else:
            assert raw['reason'] == 'local width cap'
        if n <= 3:
            assert result['probability'] == reference(gates, out)[0]
        print("Equality", n, "raw", raw.get("reason", 1 << n),
              "folded factors", len(prog.factors), "predicate nodes", prog.nodes)
    assert solve(*equality(3), width=2, fold=False)['reason'] == 'local width cap'
    assert solve(*equality(3), nodes=3)['reason'] == 'predicate node cap'
    assert solve([('H', 0)])['label'] == 'UNRESOLVED'
    assert solve([])['probability'] == 0
    assert solve([('X', 0)])['probability'] == 1


if __name__ == '__main__':
    checks()
    hidden()
