"""Statevector, spectral and promise-boundary checks for prefix interfaces."""
from fractions import Fraction
from itertools import islice
from pathlib import Path
from random import Random
import json
import numpy as np

from bqp_experiment_v5 import BudgetExceeded, parity, random_circuit, reference
from commuting_core import decide as previous
from commuting_core_checks import nonlinear_chain
from prefix_interface import ONE, THIRD, exact_spectrum, find_summary, interfaces, required_wires, solve


def selector(q, start, complement=False):
    """Randomly select constant zero (1/4), X readout (1/4), or Z readout (1/2)."""
    u, v, z, flag, t = range(start, start+5)
    g = [('H', u), ('H', v), ('CX', z, q), ('CCX', u, q, z), ('CX', z, q),
         ('H', q), ('CX', z, t), ('X', u), ('CCX', u, v, flag), ('CCX', flag, q, t)]
    if complement:
        g.append(('X', t))
    return g, t


def dense(effect, n):
    d = 1 << n
    matrix = np.zeros((d, d))
    for (x, z), c in effect.items():
        for b in range(d):
            matrix[b ^ x, b] += float(c) * (-1 if parity(b & z) else 1)
    assert np.array_equal(matrix, matrix.T)
    return np.linalg.eigvalsh(matrix)


def spectral_checks():
    rng = Random(689)
    for _ in range(50):
        n = rng.randrange(1, 4)
        effect = {}
        for x in range(1 << n):
            for z in range(1 << n):
                c = rng.randrange(-2, 3)
                if not parity(x & z) and c:
                    effect[x, z] = Fraction(c, 1 << (2*n+1))
        spec = exact_spectrum(effect, 64, 8)
        assert spec is not None
        ev = dense(effect, n)
        assert len(set(np.round(ev, 9))) == len(spec.diagonal)
        for t in (Fraction(-1, 3), Fraction(-1, 7), Fraction(1, 7), Fraction(1, 3)):
            for sign in (1, -1):
                vals = sign*(ev - float(t))
                assert spec.beyond(t, sign) == bool(vals.min() > 1e-10)
    effect = {(0, 1): ONE/2, (2, 0): ONE/16}
    assert find_summary(effect, keep_cap=1, tolerance=ONE/16) == (1, {(0, 1): ONE/2})
    assert find_summary(effect, keep_cap=1, tolerance=ONE/32) is None
    assert find_summary(effect, keep_cap=0, tolerance=ONE/8) is None
    for sign in (1, -1):
        at_edge = exact_spectrum({(0, 1): THIRD}, 4, 2)
        assert not at_edge.beyond(-sign*THIRD, sign)
    # A Krylov vector budget or degree that expires gives no extremum claim.
    assert exact_spectrum({(0, 1): THIRD, (1, 0): THIRD}, 1, 2) is None
    assert exact_spectrum({(0, 1): THIRD}, 2, 1) is None
    print('50 independent dense spectral comparisons and strict endpoint checks passed.')


def gate_checks():
    rng = Random(89)
    for _ in range(100):
        n = rng.randrange(3, 6)
        gates = random_circuit(n, rng.randrange(5, 23), rng)
        out, bits = rng.randrange(n), rng.randrange(1 << n)
        truth = reference(gates, out, bits)[0]
        cert = solve(gates, out, bits, term_cap=256, degree_cap=8)
        assert cert.lower <= truth <= cert.upper
        i, initial = list(interfaces(gates, out, bits, term_cap=1024))[-1]
        assert i == 0 and initial.get((0, 0), 0) == 1-2*truth
    for g, o, b in [([], 90, 1 << 90), ([('H', 8)], 100, 0)]:
        cert = solve(g, o, b)
        assert cert.lower == cert.upper == reference(g, o, b)[0]
    print('100 small circuits checked including nonzero initial states.')


def one_qubit_checks():
    for complement in (False, True):
        g, t = selector(0, 1, complement)
        _, effect = list(interfaces(g, t, open_inputs=[0]))[-1]
        sign = -1 if complement else 1
        assert effect == {(0, 0): sign*ONE/4, (0, 1): sign*ONE/2, (1, 0): sign*ONE/4}
        assert required_wires(effect, list(range(6))) == (0,)
        spec = exact_spectrum(effect, 3, 2)
        cert = spec.certificate(0)
        assert cert.label == ('YES' if complement else 'NO')
        center = effect[0, 0]
        radius = sum(abs(c) for w, c in effect.items() if w != (0, 0))
        assert center-radius <= -THIRD and center+radius >= THIRD
        for prep in ([], [('X', 0)], [('H', 0)], [('X', 0), ('H', 0)]):
            p = reference(prep+g, t)[0]
            assert cert.lower <= p <= cert.upper
    # Acceptance effect of the one-wire hardness reduction is diag(0,p).
    for xgate, p in [([], Fraction(1, 4)), ([('X', 2)], Fraction(3, 4))]:
        src = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)] + xgate
        suffix = src + [('CCX', 2, 3, 4)]
        _, effect = list(interfaces(suffix, 4, open_inputs=[3]))[-1]
        assert effect == {(0, 0): 1-p, (0, 1 << 3): p}
    print('Coherent selectors, both labels and one-wire hardness reduction verified.')


def chain_and_archive():
    for m in (2, 24, 1000):
        for complement in (False, True):
            g, o = nonlinear_chain(m, complement)
            cert = solve(g, o)
            assert cert.label == ('YES' if complement else 'NO')
            assert len(g)-cert.cut == 3+int(complement)
            cut, effect = next(islice(interfaces(g, o), 4+int(complement), None))
            assert effect == {(0, 0): (-1 if complement else 1)*ONE/2}
            assert not required_wires(effect, list(range(3*m)))
    v = json.loads((Path(__file__).parent/'coverage_reduction_witness.json').read_text())
    g, o = v['gates'], v['output']
    assert solve(g, o).label == 'UNRESOLVED'
    try:
        list(interfaces(g, o))
    except BudgetExceeded:
        pass
    else:
        raise AssertionError('expected the archived term cap to be exceeded')
    old_p = Fraction(97576081, 536870912)
    for comp in (False, True):
        suffix, t = selector(o, 82, comp)
        cert = solve(g+suffix, t)
        truth = (1-(ONE/8+old_p/2)) if comp else (ONE/8+old_p/2)
        assert cert.cut == len(g) and cert.lower <= truth <= cert.upper
        assert previous(g+suffix, t).label == 'UNRESOLVED'
        assert cert.label == ('YES' if comp else 'NO')
        print(len(g+suffix), 'gates; cut', cert.cut, 'label', cert.label, 'p =', truth)
    print('Original 324-gate circuit still unresolved. Chains verified through 1,000 stages.')


if __name__ == '__main__':
    spectral_checks()
    gate_checks()
    one_qubit_checks()
    chain_and_archive()
