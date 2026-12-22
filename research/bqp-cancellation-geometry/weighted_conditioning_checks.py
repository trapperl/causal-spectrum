"""Exact checks for the uniform-conditioning barrier and exception-weighted certificate."""
from fractions import Fraction
from random import Random
from unittest.mock import patch

from bqp_experiment_v5 import reference
import joint_pattern
from conditional_parity_certificate import analyze, decide


def make_circuit(r, flip=False, selector_width=None, nonlinear=False):
    if selector_width is None:
        selector_width = r
    seeds = 2*selector_width + 4*r
    gates = [('H', i) for i in range(seeds)]
    a, b = seeds, seeds + 1
    for i in range(selector_width):
        gates.extend([('CX', i, a), ('CX', selector_width+i, b)])
    first_guard = b + 1
    if nonlinear:
        # Replace each selector by one plus the product of two independent fair bits.
        # The linear version uses long parities; this companion uses four selector seeds.
        if selector_width != 2:
            raise ValueError('use selector_width=2 for the nonlinear companion')
        gates = [('H', i) for i in range(seeds)] + [
            ('X', a), ('CCX', 0, 1, a), ('X', b), ('CCX', 2, 3, b)]
    for i in range(r):
        u, v, x, w = range(2*selector_width + 4*i, 2*selector_width + 4*i + 4)
        guard = first_guard + i
        helper = first_guard + r + i
        gates.extend([('X', guard), ('CCX', a, b, guard), ('CCX', a, u, guard),
                      ('CCX', b, v, guard), ('CCX', a, x, helper), ('CCX', helper, w, guard)])
    out = first_guard
    for i in range(1, r):
        target = first_guard + 2*r + i
        gates.append(('CCX', out, first_guard+i, target))
        out = target
    if flip:
        gates.append(('X', out))
    return gates, out


def pattern_mass(r):
    return Fraction(1, 4) + Fraction(3, 4 << r)


def family_checks():
    for r in (2, 3, 4, 5, 6, 12, 32, 64):
        gates, out = make_circuit(r)
        assert len(gates) == 15*r-1
        comp = joint_pattern.compile_joint(gates, out)
        assert comp.named_controls == r
        reduced = joint_pattern.reduce_pattern(comp.polynomials, comp.target, comp.variables)
        assert not reduced.layers and len(reduced.polynomials) == 2*r
        parts = joint_pattern.factor_moments(comp).parts
        assert len(parts) == 1 and len(parts[0].equations) == r
        for flip in (False, True):
            gates, out = make_circuit(r, flip)
            uniform = analyze(gates, out).certificate
            assert (uniform.lower, uniform.upper) == (0, 1)
            cert = decide(gates, out)
            p = pattern_mass(r)
            assert (cert.lower, cert.upper) == ((1-p, 1) if flip else (0, p))
            if r >= 4:
                assert cert.label == ('YES' if flip else 'NO')
            if r <= 3:
                small, so = make_circuit(r, flip, selector_width=1)
                assert reference(small, so)[0] == (1-p if flip else p)
        if 4 <= r <= 6:
            gauss = joint_pattern.quadratic_gap
            count = 0

            def counted(*args):
                nonlocal count
                count += 1
                return gauss(*args)

            with patch.object(joint_pattern, 'quadratic_gap', counted):
                cert = joint_pattern.solve(gates, out, inverse_error=4)
            assert count == 4**r-1 and cert.lower == cert.upper == 1-pattern_mass(r)
            print(f'r={r}: {count} exact Gauss calls; weighted AND upper bound {pattern_mass(r)}')
    print('Weighted gate certificates and structural obstruction verified through 64 guards.')


def nonlinear_checks():
    for r in (2, 3, 4, 8, 16, 32):
        for flip in (False, True):
            gates, out = make_circuit(r, flip, selector_width=2, nonlinear=True)
            assert len(gates) == 11*r + 7 + int(flip)
            comp = joint_pattern.compile_joint(gates, out)
            assert comp.named_controls == 6*r
            reduced = joint_pattern.reduce_pattern(comp.polynomials, comp.target, comp.variables)
            assert not reduced.layers and len(reduced.polynomials) == 7*r
            parts = joint_pattern.factor_moments(comp).parts
            assert len(parts) == 1 and len(parts[0].equations) == 6*r
            for cert in (analyze(gates, out).certificate, decide(gates, out)):
                assert (cert.lower, cert.upper) == (0, 1)
            p = Fraction(1, 16) + Fraction(15, 16 << r)
            assert p <= Fraction(1, 3)
            if r <= 3:
                assert reference(gates, out)[0] == (1-p if flip else p)
            if r == 2 and not flip:
                gauss = joint_pattern.quadratic_gap
                count = 0

                def counted(*args):
                    nonlocal count
                    count += 1
                    return gauss(*args)

                with patch.object(joint_pattern, 'quadratic_gap', counted):
                    exact = joint_pattern.solve(gates, out, inverse_error=4)
                assert exact.lower == exact.upper == p
                assert count == 16383
                print(f'Nonlinear r=2: {len(gates)} gates, p={p}, {count} Gauss calls.')
    print('Nonlinear family: both conditioning certificates miss through 32 guards.')


def neighbor_checks():
    # Check the neighborhood inequality independently on small rational products,
    # including deterministic coordinates, then mix them and permute the labels.
    rng = Random(431)
    for _ in range(120):
        r = rng.randint(2, 6)
        joint = [Fraction(0)] * (1 << r)
        neighbors = set()
        theta = Fraction(0)
        for _ in range(3):
            permutation = [0] + rng.sample(range(1, 1 << r), (1 << r)-1)
            neighbors.update(permutation[1 << i] for i in range(r))
            q = [Fraction(rng.randint(0, 4), 4) for i in range(r)]
            probs = [Fraction(1)]
            for qi in q:
                probs = [x*qi for x in probs] + [x*(1-qi) for x in probs]
            theta = max(theta, probs[0])
            for label, p in zip(permutation, probs):
                joint[label] += p / 3
        assert sum(joint) == 1
        assert sum(joint[v] for v in neighbors) >= (1-theta)*joint[0]


def certificate_controls():
    rng = Random(830)
    for _ in range(100):
        gates = [('H', i) for i in range(5)]
        for _ in range(16):
            arity = rng.choice((1, 2, 3, 3))
            gates.append((('X', 'CX', 'CCX')[arity-1], *rng.sample(range(8), arity)))
        gates.extend([('CCX', 5, 6, 8), ('CCX', 7, 8, 9)])
        if rng.randrange(2):
            gates.append(('X', 9))
        cert = decide(gates, 9)
        assert cert.lower <= reference(gates, 9)[0] <= cert.upper
    # The inactive hyperplanes a=0 and a=1 must stay separate.
    gates = [('H', i) for i in range(3)] + [('X', 3), ('X', 4),
             ('CCX', 0, 1, 3), ('CX', 2, 4), ('CCX', 0, 2, 4), ('CCX', 3, 4, 5)]
    cert = decide(gates, 5)
    assert cert.upper == Fraction(3, 4)
    assert reference(gates, 5)[0] <= cert.upper


def conditioning_lift(source, output):
    """Three independent source runs, reversible majority, then four product guards."""
    wires = sorted({output} | {q for gate in source for q in gate[1:]})
    ids = {q: j for j, q in enumerate(wires)}
    gates, outputs = [], []
    for copy in range(3):
        start = copy*len(wires)
        gates.extend((name, *(start + ids[q] for q in qs)) for name, *qs in source)
        outputs.append(start + ids[output])
    selector = 3*len(wires)
    a, b, c = outputs
    gates.extend([('CCX', a, b, selector), ('CCX', b, c, selector), ('CCX', a, c, selector)])
    for i in range(4):
        payload = selector + 1 + i
        flag = selector + 5 + i
        gates.extend([('H', payload), ('CX', selector, flag), ('CX', payload, flag),
                      ('CCX', selector, payload, flag)])
    result = selector + 5
    for i in range(1, 4):
        target = selector + 8 + i
        gates.append(('CCX', result, selector + 5 + i, target))
        result = target
    return gates, result, selector


def reduction_checks():
    quarter = [('H', 0), ('H', 1), ('CCX', 0, 1, 2)]
    for gates, out in (([('H', 7), ('H', 7)], 7), ([('X', 3)], 3),
                       (quarter, 2), (quarter + [('X', 2)], 2)):
        p = reference(gates, out)[0]
        larger, new_out, selector = conditioning_lift(gates, out)
        weight = 3*p*p - 2*p**3
        assert reference(larger, selector)[0] == weight
        actual = reference(larger, new_out)[0]
        assert actual == weight + (1-weight)/16
        assert (actual <= Fraction(1, 3)) == (p <= Fraction(1, 3))
        assert (actual >= Fraction(2, 3)) == (p >= Fraction(2, 3))


if __name__ == '__main__':
    family_checks()
    nonlinear_checks()
    reduction_checks()
    neighbor_checks()
    certificate_controls()
