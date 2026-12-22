"""Exact checks for the single-wire induction note. Python 3.10+, standard library.
With --archive, also run beside the files on the research/bqp-guarded-parity-replay branch.
"""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from random import Random
from pathlib import Path
import json
import sys


def encode(gates, n, output):
    """Encode an all-zero input circuit and expose its output only on the last H."""
    r, minus = 2*n, 2*n+1
    circuit = [('X', minus), ('H', minus)]
    for a in range(0, 2*n, 2):
        circuit += [('H', a), ('CX', a, a+1)]

    def logical_h(a):
        b = a+1
        cz = [('CX', a, r), ('H', r), ('CX', b, r), ('H', r), ('CX', a, r)]
        circuit.extend(cz + [('H', a)] + cz + [('CX', b, minus)])

    for op, *qs in gates:
        a = 2*qs[-1]
        if op == 'H':
            logical_h(a)
        elif op in ('X', 'CX', 'CCX'):
            for controls in product(*[(2*q, 2*q+1) for q in qs[:-1]]):
                circuit.append((op, *controls, a))
        else:
            raise ValueError(op)
    logical_h(2*output)
    circuit.append(('H', 2*output))
    return circuit, 2*output


def simulate(gates, n, output, audit=False):
    """Unnormalized integer amplitudes. A local unitary changes only touched marginals."""
    state = {0: 1}
    for i, (op, *qs) in enumerate(gates):
        new = defaultdict(int)
        t = 1 << qs[-1]
        mask = sum(1 << q for q in qs[:-1])
        for x, w in state.items():
            if op == 'H':
                new[x & ~t] += w
                new[x | t] += -w if x & t else w
            else:
                new[x ^ t if x & mask == mask else x] += w
        state = {x: w for x, w in new.items() if w}
        if audit and i < len(gates)-1:
            norm = sum(w*w for w in state.values())
            for q in range(n):
                ones = sum(w*w for x, w in state.items() if x >> q & 1)
                assert 2*ones in (0, norm, 2*norm), (i, q, ones, norm)
    return Fraction(sum(w*w for x,w in state.items() if x >> output & 1),
                    sum(w*w for w in state.values()))


def compiler_checks():
    rng = Random(191024)
    examples = []
    for flip in (0, 1):
        g = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)] + [('X', 2)]*flip
        examples.append((g, 2))
    for _ in range(100):
        g = []
        for _ in range(12):
            op = rng.choice(['H', 'H', 'X', 'CX', 'CCX'])
            g.append((op, *rng.sample(range(3), {'H':1,'X':1,'CX':2,'CCX':3}[op])))
        examples.append((g, rng.randrange(3)))
    cuts = 0
    for j, (g, output) in enumerate(examples):
        enc, target = encode(g, 3, output)
        p = simulate(g, 3, output)
        assert simulate(enc, 8, target, audit=True) == p
        if j < 2:
            assert p == Fraction(1+2*j, 4)
            print(f'{len(enc)} gates, p={p}, all proper prefixes verified')
        cuts += len(enc)  # Includes the initial zero state.
    print(f'{len(examples)} encoded circuits, {cuts} proper cuts, all outputs match')


def archive_checks():
    from bqp_experiment_v5 import prefix_symmetries, known_value, reference, cone
    from collective_swap_reduction import collective_swap
    from reachable_readout import Analysis

    def edges(gates, wire):
        hist, n, _ = prefix_symmetries(gates, wire, 0)
        last = [0]*n
        for i, gate in enumerate(gates, 1):
            last[gate[-1]] = i
        for q in range(n):
            if last[q] == len(gates):
                continue
            sign = known_value(0, (1 << wire) ^ (1 << q), hist[-1], n)
            if sign in (1, -1):
                yield last[q], q, int(sign == -1)

    data = json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())
    out = data['linked_output']
    for flip in (0, 1):
        g, f = collective_swap(data['linked_gates'] + [('X', out)]*flip, out, 3)
        a = Analysis(g, f)
        assert not list(a.transitions(len(g), f))
        for cut, q, delta in edges(a.gates, a.out):
            for i, w, bit in a.transitions(cut, q):
                if w is None:
                    continue
                small = cone(a.gates[:i], w)
                if len({w} | {v for gate in small for v in gate[1:]}) > 6:
                    continue
                p = reference(small, w)[0]
                if bit ^ delta:
                    p = 1-p
                assert p == Fraction(21+22*flip,64)
                print(f'{len(g)} gates -> ({cut}, {q}, {delta}) -> ({i}, {w}, {bit ^ delta})'
                      f' -> {len(small)} gates, p={p}')
                break
            else:
                continue
            break
        else:
            raise AssertionError('missing reduction')


if __name__ == '__main__':
    compiler_checks()
    if '--archive' in sys.argv:
        archive_checks()
