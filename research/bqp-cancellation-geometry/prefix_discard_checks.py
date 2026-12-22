"""Verify charged omissions, the swap obstruction, and the single-deletion reduction."""
from fractions import Fraction
from itertools import product
from random import Random

import numpy as np

from bqp_experiment_v5 import reference
from prefix_discard import analyze, coherent_charge
from prefix_discard_families import rare_controls, swap_pair, deletion_reduction


def replay_charges(gates, out, result):
    # At each deletion the original prefix remains, while higher-index edits are in force.
    working = gates.copy()
    previous = reference(working, out)[0]
    for index, _, charge in reversed(result.omissions):
        del working[index]
        current = reference(working, out)[0]
        assert abs(previous-current) <= charge
        previous = current
    assert working == result.residual
    assert sum(item[2] for item in result.omissions) == result.error < Fraction(1, 8)


def random_checks():
    rng = Random(19345)
    for _ in range(100):
        gates = []
        for _ in range(15):
            name, k = rng.choice([('H', 1), ('X', 1), ('CX', 2), ('CCX', 3)])
            gates.append((name, *rng.sample([2, 5, 11, 19, 24], k)))
        out = rng.choice([2, 5, 11, 19, 24])
        p = reference(gates, out)[0]
        res = analyze(gates, out, rng.choice([1, 8, 64]))
        replay_charges(gates, out, res)
        assert res.certificate.lower <= p <= res.certificate.upper
        wrapped, measured = deletion_reduction(gates, out)
        assert reference(wrapped, measured)[0] == p
        assert p-reference(wrapped[:-1], measured)[0] == p/4
    # A rarer guard ensures a nonzero coherent charge strictly below 1/8.
    n = 10
    coherent = [('H', q) for q in range(n)]
    acc = 0
    for i in range(1, n):
        coherent.append(('CCX', acc, i, n+i))
        acc = n+i
    out = 2*n
    coherent.extend([('CX', acc, out), ('H', out)])
    res = analyze(coherent, out, 1 << n)
    assert (len(coherent)-2, Fraction(1, 1024), Fraction(1, 16)) in res.omissions
    replay_charges(coherent, out, res)
    for d in range(2, 53):
        r = Fraction(1, d)
        assert coherent_charge(r, 317)**2 >= min(1, 4*r)


def coherent_control_example():
    # Four-bit Grover search for the unique all-ones word, with two iterations.
    data = range(4)
    minus, ab, abc, out = range(4, 8)
    gates = [('X', minus), ('H', minus)] + [('H', q) for q in data]
    work = [('CCX', 0, 1, ab), ('CCX', ab, 2, abc)]
    oracle = work + [('CCX', abc, 3, minus)] + work[::-1]
    candidate = len(gates)+len(work)
    prepare = [('H', q) for q in data] + [('X', q) for q in data]
    for _ in range(2):
        gates.extend(oracle + prepare + oracle + prepare[::-1])
    gates.extend(work + [('CCX', abc, 3, out)])
    r = reference(gates[:candidate]+[('CCX', abc, 3, out)], out)[0]
    p = reference(gates, out)[0]
    changed = reference(gates[:candidate]+gates[candidate+1:], out)[0]
    assert (r, p, changed) == (Fraction(1, 16), Fraction(3721, 4096), Fraction(121, 256))
    assert p-changed > Fraction(1, 8) > r
    assert candidate not in {i for i, _, _ in analyze(gates, out).omissions}


def swap_checks():
    for m in (1, 2, 3, 4, 8, 16):
        p = 1-(1+Fraction(1, 2**m))**2/4
        for flip in (False, True):
            g, out = swap_pair(m, flip)
            if m <= 3:
                assert reference(g, out)[0] == (1-p if flip else p)
            if m >= 3:
                res = analyze(g, out, 32)
                assert not res.omissions and res.certificate.label == 'UNRESOLVED'
    # Compute all 256 four-wire Pauli coefficients directly, including Y.
    matrices = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]),
                np.diag([1, -1])]
    swap = np.eye(4)[[0, 2, 1, 3]]
    effect = np.eye(16)-np.kron(np.eye(4)+swap, np.eye(4)+swap)/4
    for a, b, c, d in product(range(4), repeat=4):
        op = np.kron(np.kron(matrices[a], matrices[b]), np.kron(matrices[c], matrices[d]))
        expected = (3*(a==b==c==d==0) - (a==b and c==d==0)/2 -
                    (a==b==0 and c==d)/2 - (a==b and c==d)/4)/4
        assert np.trace(effect@op)/16 == expected


def rare_checks():
    for count in (1, 4, 8, 24):
        for flip in (False, True):
            gates, out = rare_controls(count, flip)
            res = analyze(gates, out)
            k = (16*count-1).bit_length()
            p = (1-(1-Fraction(2, 2**k))**count)/2
            if flip:
                p = 1-p
            assert res.certificate.lower <= p <= res.certificate.upper
            assert res.certificate.label == ('YES' if flip else 'NO')
            assert all(i in {j for j, _, _ in res.omissions} for i in range(len(gates)-count, len(gates)))
            assert res.error < Fraction(1, 8)


if __name__ == '__main__':
    random_checks()
    coherent_control_example()
    swap_checks()
    rare_checks()
    print('100 gate lists: individual charges, telescoped intervals and deletion-reduction identities passed.')
    print('Swap effects matched independent statevectors and the full one-pair Pauli expansion.')
    print('All final rare-control toggles were omitted through 24 blocks, for both promise labels.')
