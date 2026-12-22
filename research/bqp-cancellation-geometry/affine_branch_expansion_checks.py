"""Regression checks for physical branch weights, alias removal and proof families."""
from collections import Counter
from fractions import Fraction
from random import Random

from affine_branch_expansion import affine_branches, analyze, component_plans, conditional_interval, make_plan, solve
from bqp_experiment_v5 import reference
from joint_pattern import Compiled, compile_joint
from suffix_relevance_checks import block_circuit
from weighted_conditioning_checks import make_circuit


def weight_checks():
    # a,s,b,c are seeds; t=as, y=ab, w=yc. The guard is y.
    a, s, b, c, t, y, w = [1 << i for i in range(7)]
    system = Compiled(7, 3, ({y}, {t, a|s}, {y, a|b}, {w, y|c}), 1, False)
    plan = make_plan(system)
    leaves = list(affine_branches(plan))
    assert plan.cover == a | s | y | c
    assert Counter(weight for weight, _, _ in leaves) == {Fraction(1,8): 4, Fraction(1,16): 8}
    assert sum(weight for weight, _, _ in leaves) == 1
    assert sum(weight * conditional_interval(plan, origin, dirs, 4)[0]
               for weight, origin, dirs in leaves) == Fraction(1,4)

    # A dependent quadratic part is a sum of two retained rows plus affine terms.
    system = Compiled(7, 3, ({w}, {t, a|s}, {y, b|c}, {w, a|s, b|c, a, 0}), 1, False)
    plan = make_plan(system)
    assert len(plan.equations) == 2 and plan.guards == ({t, y, a, 0},)
    print('Unequal physical weights and affine-dependent names verified.')


def family_checks():
    for r in (2, 3, 4, 8, 16, 32):
        for flip in (False, True):
            gates, out = make_circuit(r, flip, selector_width=2, nonlinear=True)
            result = analyze(gates, out)
            p = Fraction(1,16) + Fraction(15, 16 << r)
            expected = 1-p if flip else p
            assert result.certificate.lower == result.certificate.upper == expected
            assert (result.original_names, result.retained_names) == (6*r, r+2)
            assert (result.cover_bits, result.nonempty_branches, result.total_weight) == (6,32,1)
            if r <= 3:
                assert reference(gates, out)[0] == expected
    print('Nonlinear selector family: exact probabilities on both polarities through 32 guards.')
    for m in (2, 4, 8, 16, 32):
        gates, out = block_circuit(m, fair=False)
        plan = make_plan(compile_joint(gates, out))
        assert len(plan.equations) == 2*m and plan.cover.bit_count() == 4*m
        result = analyze(gates, out, branch_budget=64)
        assert result.certificate.label == 'UNRESOLVED' and not result.nonempty_branches
    print('Independent products: exponential branch count recognized before enumeration.')


def selector_blocks(k, r):
    # Keep r guards from each copy and build one conjunction over all k*r guards.
    gates, _ = make_circuit(r, selector_width=2, nonlinear=True)
    body = gates[:-(r-1)]
    stride = max(max(gate[1:]) for gate in body) + 1
    fair, updates, guards = [], [], []
    for block in range(k):
        base = block * stride
        for name, *wires in body:
            dest = fair if name == 'H' else updates
            dest.append((name, *(base+w for w in wires)))
        guards.extend(base+6+4*r+i for i in range(r))
    out = guards[0]
    for i, guard in enumerate(guards[1:]):
        target = k*stride+i
        updates.append(('CCX', out, guard, target))
        out = target
    return fair+updates, out


def combined_checks():
    for k, r in ((2, 2), (3, 2), (2, 3), (8, 16)):
        gates, out = selector_blocks(k, r)
        plan = make_plan(compile_joint(gates, out))
        _, parts = component_plans(plan)
        assert plan.cover.bit_count() == 6*k
        assert len(parts) == k
        assert all(len(local.equations) == r+2 and local.cover.bit_count() == 6
                   for _, local in parts)
        if k*r <= 6:
            p = (Fraction(1,16) + Fraction(15, 16 << r))**k
            for flip in (False, True):
                cert = solve(gates + ([('X', out)] if flip else []), out)
                assert cert.lower == cert.upper == (1-p if flip else p)
            assert solve(gates, out, branch_budget=63).label == 'UNRESOLVED'
    for m in (2, 4, 8, 16, 32):
        gates, out = block_circuit(m, fair=False)
        p = 1 - ((1-Fraction(3,4)**m)/2)**2
        cert = solve(gates, out)
        assert cert.lower == cert.upper == p
    print('Composed selector blocks: exact small cases; 8 x 16 uses 64 local configurations per block.')
    print('Combined solver also prices independent product blocks exactly through m=32.')


def gate_checks():
    rng = Random(8531)
    for _ in range(100):
        gates = [('H', wire) for wire in (4, 1, 6, 3)]
        for _ in range(14):
            arity = rng.randrange(1, 4)
            gates.append((('X', 'CX', 'CCX')[arity-1], *rng.sample(range(8), arity)))
        out = rng.randrange(8)
        report = analyze(gates, out, branch_budget=4096)
        cert = report.certificate
        assert report.total_weight == 1
        assert cert.lower <= reference(gates, out)[0] <= cert.upper
        assert cert.upper-cert.lower <= Fraction(1,4)
        combined = solve(gates, out)
        assert combined.lower <= reference(gates, out)[0] <= combined.upper
        assert combined.upper-combined.lower <= Fraction(1,4)
    # Keep eleven quadratic guards after translation reduction, forcing approximate masks at D=2.
    width = 11
    guards = tuple({3 << (2*i)} for i in range(width))
    plan = make_plan(Compiled(2*width, 0, guards, (1 << width)-1, False))
    weight, origin, dirs = next(affine_branches(plan))
    lo, hi = conditional_interval(plan, origin, dirs, 2)
    assert weight == 1 and lo <= Fraction(1,4**width) <= hi and 0 < hi-lo <= Fraction(1,2)
    print('100 gate-level comparisons and a nonexact small-bias branch interval verified.')


if __name__ == '__main__':
    weight_checks()
    family_checks()
    combined_checks()
    gate_checks()
