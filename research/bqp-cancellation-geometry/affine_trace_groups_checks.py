"""Run in the research directory. --large-masks also exercises inexact field masks."""
import json
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random
import sys

import numpy as np

from affine_trace_groups import analyze, _character_basis, _compose, _product, _trace
from bqp_experiment_v5 import reference
from collective_swap_reduction import collective_swap
from prefix_discard_families import swap_pair
from shared_value_messages import decide


def bank(n, actions, desired):
    gates = []
    for a in range(n):
        gates.extend([('H', a), ('CX', a, n+a)])
    flags = range(2*n, 2*n+len(actions))
    for f, word in zip(flags, actions):
        gates.append(('H', f))
        for op in word:
            if op[0] == 'swap':
                _, a, b = op
                gates.extend([('CX', a, b), ('CCX', f, b, a), ('CX', a, b)])
            else:
                gates.append(('CX' if len(op) == 2 else 'CCX', f, *op[1:]))
        gates.append(('H', f))
    for f, bit in zip(flags, desired):
        if not bit:
            gates.append(('X', f))
    out = flags[0]
    for i, f in enumerate(flags[1:]):
        t = flags.stop+i
        gates.append(('CCX', out, f, t))
        out = t
    return gates, out


def positive_checks():
    for n in (1, 2, 3, 12, 128):
        for flip in (False, True):
            g, o = swap_pair(n, flip)
            p = 1-(1+Fraction(1, 2**n))**2/4
            result = decide(g, o)
            assert result.lower == result.upper == (1-p if flip else p)
    rng = Random(3261)
    for _ in range(65):
        words = []
        for _ in range(3):
            ops = [op for op in [('X', 2), ('X', 3), ('CX', 0, 2), ('CX', 1, 3),
                                  ('CX', 1, 2)] if rng.randrange(2)]
            words.append(ops)
        g, o = bank(4, words, [rng.randrange(2) for _ in words])
        cert = analyze(g, o)
        assert cert.lower == cert.upper == reference(g, o)[0]
        mixed = g[:8]+[('H', 2), ('CCX', 0, 1, 2), ('H', 7), ('CX', 5, 6)]+g[8:]
        assert analyze(mixed, o) == cert and reference(mixed, o)[0] == cert.lower
    # Overlapping commuting wire permutations on a single four-coordinate orbit.
    actions = [[('swap', 0, 1), ('swap', 2, 3)], [('swap', 0, 2), ('swap', 1, 3)]]
    for t in product(range(2), repeat=2):
        g, o = bank(4, actions, t)
        assert analyze(g, o).lower == reference(g, o)[0]
    # Read a genuinely affine equation on flags.
    g, o = bank(4, actions, [1, 1])
    g = g[:-1]+[('CX', 8, 9)]
    assert analyze(g, 9).lower == reference(g, 9)[0]
    for k in (8, 20, 64):
        shears = [('CX', 0, j+1) for j in range(k)]
        g, o = bank(k+1, [[op] for op in shears]+[shears], [0]*k+[1])
        cert = decide(g, o)
        assert cert.lower == cert.upper == 0 and 'opposite signs' in cert.method
        assert decide(g+[('X', o)], o).lower == 1
    g, o = bank(16, [[('swap', 2*i, 2*i+1)] for i in range(8)], [0]*8)
    cert = analyze(g, o)
    assert cert.lower == 0 and cert.upper == Fraction(3, 4)**8
    assert 'orbit' in cert.method
    for k in ((9, 19) if '--large-masks' in sys.argv else (9,)):
        g, o = bank(k+1, [[('CX', 0, j+1)] for j in range(k)], [0]*k)
        truth = (1+Fraction(1, 2**k))/2
        cert = analyze(g, o)
        assert cert.lower <= truth <= cert.upper and cert.upper-cert.lower < Fraction(1, 8)
        if k == 19:
            assert cert.upper > cert.lower


def basis_checks():
    # Regular translations on eight wire positions over F_2^3. Mixed second differences
    # are nonzero, so treating all affine matrices minus I as simply additive is unsound.
    ident = tuple(1 << i for i in range(9))
    translations = [(1, *(1 << (1+(i^j)) for i in range(8))) for j in range(1, 8)]
    for t in range(1 << len(translations)):
        witnesses = {}
        for s in range(1 << len(translations)):
            g = _product(translations, s, ident)
            witnesses.setdefault(g, set()).add((s&t).bit_count() % 2)
        reduced = _character_basis(translations, t, ident)
        assert (reduced is None) == any(len(signs) > 1 for signs in witnesses.values())
        if reduced is not None:
            assert len(reduced) == 3
            assert all(bit in witnesses[g] for g, bit in reduced)
    for g in translations:
        assert _compose(g, g) == ident and _trace(g) == Fraction(1, 16)


def boundary_checks():
    # The naive commuting formula predicts zero probability of an A,C mismatch.
    a, b = [('swap', 0, 1)], [('swap', 1, 2)]
    g, _ = bank(3, [a, b, a], [1, 1, 1])
    g = g[:-2]+[('CX', 6, 8)]
    assert analyze(g, 8) is None and reference(g, 8)[0] == Fraction(3, 16)
    assert 1-Fraction(13, 16)**6 > Fraction(2, 3)
    rng = Random(6102)
    for _ in range(45):
        source = []
        for _ in range(7):
            name, k = rng.choice([('H', 1), ('X', 1), ('CX', 2), ('CCX', 3)])
            source.append((name, *rng.sample([1, 6, 9], k)))
        out = rng.choice([1, 6, 9])
        g, o = collective_swap(source, out, rng.randrange(1, 4))
        assert reference(g, o)[0] == reference(source, out)[0]
    # Independently construct the two conditional data densities and trace out each qubit.
    m = 3
    densities = []
    for secret in (0, 1):
        rho = np.zeros((4**m, 4**m))
        for z in range(2**m):
            if z.bit_count() % 2 == secret:
                v = np.zeros(4**m)
                for x in range(2**m):
                    v[x | (((1 << m)-1-x) << m)] = (-1)**((z&x).bit_count())
                rho += np.outer(v, v) / 2**(2*m-1)
        densities.append(rho.reshape([2]*(4*m)))
    for i in range(2*m):
        assert np.array_equal(densities[0].trace(axis1=i, axis2=i+2*m),
                              densities[1].trace(axis1=i, axis2=i+2*m))
    assert not np.array_equal(*densities)


def archived_checks():
    root = Path(__file__).parent
    j = json.loads((root/'combined_lift_witness.json').read_text())
    from coverage_reduction import lift
    src = [tuple(g) for g in j['source_gates']]
    original, flag = j['source_output'], j['linked_output']
    assert reference(src, original)[0] == Fraction(21, 64)
    assert lift(src, original, phase_links=True) == ([tuple(g) for g in j['linked_gates']], flag)
    for suffix in ([], [('X', flag)]):
        g, out = collective_swap(j['linked_gates']+suffix, flag, 3)
        result = decide(g, out)
        assert result.label == 'UNRESOLVED'
        print(f'{len(g)} gates: {result.label}; actual p = {Fraction(43 if suffix else 21, 64)}')


if __name__ == '__main__':
    positive_checks()
    basis_checks()
    boundary_checks()
    if '--portfolio' in sys.argv:
        archived_checks()
    print('Trace certificates, character relations, orbit bounds and the collective swap reduction verified.')
