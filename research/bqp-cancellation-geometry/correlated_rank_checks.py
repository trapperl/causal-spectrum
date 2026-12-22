"""Regressions for reachable rank, conditional bias, and gate-only discovery."""
from fractions import Fraction
from itertools import product
from random import Random
from unittest.mock import patch

from affine_branch_expansion import make_plan
from bqp_experiment_v5 import BudgetExceeded, reference
from cancellation_geometry_v9 import value
from correlated_rank import block_model, conditional_models
from joint_pattern import compile_joint
from promise_grid import _parity_mean, bit_probabilities
from residual_summaries import Group, cut_ranks, input_groups
from shared_value_messages import decide


def pairs(k, shared=False, two_guards=False, flip=False):
    """Each match contributes a_left*z_right + z_left*a_right."""
    count = k*(2 if two_guards else 1)
    n = 2*count
    switch = 2*n
    fresh = switch+int(shared)
    gates = [('H',q) for q in range(fresh)]
    for i in range(n):
        a,b = 2*i,2*i+1
        z = fresh+i
        if shared:
            helper = fresh+n+i
            gates.extend([('CX',a,helper), ('CCX',a,b,helper), ('CX',a,z),
                          ('CCX',switch,helper,z)])
        else:
            gates.append(('CCX',a,b,z))
    out = fresh+n*(1+int(shared))
    for i in range(count):
        j = count+i
        target = out+int(two_guards and i>=k)
        gates.extend([('CCX',2*i,fresh+j,target),('CCX',fresh+i,2*j,target)])
    if two_guards:
        gates.append(('CCX',out,out+1,out+2))
        out += 2
    if flip:
        gates.append(('X',out))
    return gates,out,switch


def gate_checks():
    for k in (1,2,32):
        for shared,two in ((False,False),(False,True),(True,False),(True,True)):
            for flip in (False,True):
                gates,out,switch = pairs(k,shared,two,flip)
                p = (1-Fraction(3,4)**k)/2
                p = p**(2 if two else 1)/(2 if shared else 1)
                if flip:
                    p = 1-p
                if k==32:
                    # The shared-zero branch is constant and costs one exact residual state.
                    from promise_grid import residual_sum
                    def only_trivial(phase, groups, budget):
                        assert not phase-{0}, 'expanded a high-rank parity'
                        return residual_sum(phase,groups,budget)
                    with patch('promise_grid.residual_sum',side_effect=only_trivial):
                        cert = decide(gates,out)
                    expected_method = ('cut rank conditional on a shared fair seed' if shared else
                                       'cut rank on reachable correlated blocks')
                    assert cert.method == expected_method
                else:
                    cert = decide(gates,out)
                    if k==1 or not two:
                        assert reference(gates,out)[0] == p
                assert cert.lower <= p <= cert.upper and cert.upper-cert.lower <= Fraction(1,4)
                if shared or two:
                    assert cert.label == ('YES' if flip else 'NO')
                elif k==32:
                    assert cert.label == 'GAP'
    gates,out,_ = pairs(32)
    plan = make_plan(compile_joint(gates,out))
    groups = input_groups(plan,64)
    assert bit_probabilities(groups) is None
    assert all(len(group.outcomes)==3 for group in groups)
    model = block_model(plan.guards,groups)
    assert (model.dimension,model.linear_bias,model.contraction)==(2,Fraction(1,2),Fraction(61,64))
    rank = max(cut_ranks(model.guards[0],model.groups))
    assert rank == 64
    mean, err = _parity_mean(model.guards[0],model.groups,Fraction(1,16),model.contraction)
    assert mean==0 and err==Fraction(61,64)**64 and Fraction(3,4)**32 <= err < Fraction(1,16)
    gates,out,switch = pairs(32, shared=True)
    plan = make_plan(compile_joint(gates,out))
    try:
        input_groups(plan,64)
    except BudgetExceeded:
        pass
    else:
        raise AssertionError('global conditioning control unexpectedly factored')
    seed, branches = conditional_models(plan,64)
    assert seed==1<<switch and not branches[0].guards[0] and branches[1].dimension==2
    print('32 correlated pairs: effective rank 64. Found the global switch among 129 fair seeds.')


def support_checks():
    # Duplicate coordinates and a nonzero affine offset, with arbitrary physical labels.
    groups = [Group(3,((1,3),(2,1))),Group(24,((0,2),(24,2))),Group(32,((32,1),))]
    phase = {1|8,2|16,8,32,0}
    model = block_model([phase],groups)
    assert model.dimension==1 and not model.guards[0]
    assert max(cut_ranks(phase,groups))==2
    # Eight one-hot outputs of three fair bits have a seven-dimensional affine hull.
    axes = tuple(1<<i for i in range(8))
    model = block_model([{3}], [Group(255, tuple((x,1) for x in axes))])
    assert model.dimension==7 and model.linear_bias==Fraction(3,4)
    # The large-chart path keeps the sixteen occupied points instead of filling the hull.
    axes = tuple(1<<i for i in range(16))
    wide = Group((1<<16)-1,tuple((x,1) for x in axes))
    model = block_model([{1,1|2}], [wide], max_dimension=15, max_bias=Fraction(7,8))
    assert model.dimension==15 and model.linear_bias==Fraction(7,8)
    assert len(model.groups[0].outcomes)==16
    assert independent_moment(model.guards[0],model.groups)==Fraction(7,8)
    # A nontrivial support direction with vanishingly small probability fails the cap.
    assert block_model([{1}],[Group(1,((0,63),(1,1)))]) is None
    assert block_model([{1}],[Group(1,((0,63),(1,1)))],max_bias=Fraction(31,32)) is not None


def independent_moment(phase, groups):
    total = Fraction(0)
    for draw in product(*(group.outcomes for group in groups)):
        x = sum(outcome for outcome,_ in draw)
        weight = Fraction(1)
        for (_,multiplicity),group in zip(draw,groups):
            weight *= Fraction(multiplicity,sum(c for _,c in group.outcomes))
        total += (-1)**value(phase,x)*weight
    return total


def general_checks():
    rng = Random(615)
    for _ in range(100):
        groups = []
        for j in range(5):
            support = rng.sample(range(4),rng.randint(2,4))
            groups.append(Group(3<<(2*j),tuple((x<<(2*j),rng.randint(1,3)) for x in support)))
        phase = {term for term in range(1<<10) if term.bit_count()<=2 and rng.random()<0.23}
        model = block_model([phase],groups,max_bias=Fraction(9,10))
        exact = independent_moment(phase,groups)
        assert independent_moment(model.guards[0],model.groups)==exact
        ranks = cut_ranks(model.guards[0],model.groups)
        assert all(abs(exact)<=model.contraction**r for r in ranks)
        mean,err = _parity_mean(model.guards[0],model.groups,Fraction(1,32),model.contraction)
        assert mean==exact and err==0
    print('100 exact comparisons with unequal weights, dependencies, missing patterns and linear terms.')


if __name__=='__main__':
    support_checks()
    gate_checks()
    general_checks()
