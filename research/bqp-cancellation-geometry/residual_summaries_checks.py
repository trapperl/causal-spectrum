"""Independent checks of gate-derived summaries and their width certificates."""
from collections import Counter
from fractions import Fraction
from itertools import permutations
from random import Random

from affine_branch_expansion import Plan, make_plan
from bqp_experiment_v5 import BudgetExceeded, reference
from cancellation_geometry_v9 import value
from joint_pattern import compile_joint
from residual_summaries import (Group, coherent_summary, cut_ranks, fair_summary, input_groups,
                                interaction_order, ordered_sum, parity_profile, residual_sum)
from shared_value_messages import solve
from shared_value_messages_checks import interference, products


def clique_checks():
    for k in (4,5,12,32,64,96):
        counts = [1,0,0,0]
        for _ in range(k):
            counts = [3*counts[j] + counts[(j-1)%4] for j in range(4)]
        expected = Fraction(counts[2]+counts[3],4**(k+1))
        for flip in (False,True):
            gates,out = products(k,'clique',flip)
            plan = make_plan(compile_joint(gates,out))
            groups = input_groups(plan,4)
            phase = max(plan.guards,key=len)
            result = residual_sum(phase,groups,4)
            assert result.widths[:4] == (1,2,3,4) and max(result.widths) == 4
            assert max(cut_ranks(phase,groups)) == 1
            if k==12:
                profiles = parity_profile(gates,out,1 << plan.guards.index(phase),branch_budget=4)
                assert all(p.upper_states == 4 and p.lower_states == 2 for p in profiles)
            cert = solve(gates,out,branch_budget=4)
            assert cert.lower == cert.upper == (1-expected if flip else expected)
            if k<=5:
                assert reference(gates,out)[0] == cert.lower
        if k==12:
            assert len(gates)-1 == 106 and expected == Fraction(284193,2097152)
    print('Dense clique: four states at every tested size through 96 products, both polarities.')


def different_dense_family():
    for d in (3,5,6):
        # Distinct binary vectors label independent products. Pair by dot product modulo two.
        labels = list(range(1,1<<d))
        k = len(labels)
        gates = [('H',i) for i in range(2*k)]
        gates.extend(('CCX',2*i,2*i+1,2*k+i) for i in range(k))
        out = 3*k
        for j,v in enumerate(labels):
            for i,u in enumerate(labels[:j]):
                if (u&v).bit_count()%2:
                    gates.append(('CCX',2*k+i,2*k+j,out))
        compiled = compile_joint(gates,out)
        plan = make_plan(compiled)
        groups = input_groups(plan,4)
        phase, = plan.guards
        ranks = cut_ranks(phase,groups)
        assert max(ranks) <= d
        # Independent signed count indexed by XOR of the active labels.
        mass = {0:1}
        for v in labels:
            following = Counter()
            for signature,count in mass.items():
                following[signature] += 3*count
                following[signature^v] += (-1)**((signature&v).bit_count()%2)*count
            mass = following
        expected = (1-Fraction(sum(mass.values()),4**k))/2
        budget = 2 << d
        cert = fair_summary(compiled,4,budget)
        assert cert.lower == cert.upper == expected
        if d==3:
            assert reference(gates,out)[0] == expected
    print('Dot-product graphs through 63 distinct labels agree with an independent signed count.')


def local_law_checks():
    a,b,c,d,e,f,z = [1<<j for j in range(7)]
    # One name depends on six seeds. Expose both a and z to test their correlation.
    definition = {z,a|b,a|c,a|d,a|e,a|f}
    plan = Plan(6,(definition,),({a|z},),1,0)
    group, = input_groups(plan,8)
    assert dict(group.outcomes) == {0:32,a:16,a|z:16}
    try:
        input_groups(plan,7)
    except BudgetExceeded:
        pass
    else:
        raise AssertionError('local law cap was ignored')
    # A small seed group with several exposed coordinates exercises the direct path.
    plan = Plan(2,({c,a|b},),({a,b,c},),1,0)
    group, = input_groups(plan,4)
    assert dict(group.outcomes) == {0:1,a:1,b:1,a|b|c:1}


def order_and_width_checks():
    groups = [Group(1<<i,((0,3),(1<<i,1))) for i in range(16)]
    matching = {(1<<i)|(1<<(i+8)) for i in range(8)}
    assert max(cut_ranks(matching,groups)) == 8
    try:
        residual_sum(matching,groups,4)
    except BudgetExceeded:
        pass
    else:
        raise AssertionError('unmerged states exceeded cap')
    alternative = interaction_order(matching,groups)
    assert max(cut_ranks(matching,alternative)) == 1
    result = ordered_sum(matching,groups,4)
    assert Fraction(result.gap,result.mass) == Fraction(7,8)**8
    # Every order of a six-vertex grid; a cut of rank r forces at least 2^r states.
    rows,cols = 2,3
    edges = set()
    for i in range(rows*cols):
        if i%cols+1<cols:
            edges.add((1<<i)|(1<<(i+1)))
        if i+cols<rows*cols:
            edges.add((1<<i)|(1<<(i+cols)))
    for order in permutations(groups[:6]):
        ranks = cut_ranks(edges,order)
        widths = residual_sum(edges,order,128).widths[1:]
        assert all(1<<r <= w <= 2<<r for r,w in zip(ranks,widths))
    print('Rank bounds on all 720 orders of a small grid; interaction order recovers the matching.')


def general_checks():
    rng = Random(711)
    for _ in range(120):
        n = rng.randint(2,8)
        phase = {t for t in range(1<<n) if t.bit_count()<=3 and rng.random()<0.18}
        groups = [Group(1<<i,((0,1),(1<<i,1))) for i in range(n)]
        rng.shuffle(groups)
        result = residual_sum(phase,groups,1<<n)
        assert result.gap == sum((-1)**value(phase,x) for x in range(1<<n))
        assert all(w<=2<<r for w,r in zip(result.widths[1:],cut_ranks(phase,groups)))
    # Sixteen exposed fair factors force the approximate-mask branch at D=4.
    gates = [('H',i) for i in range(16)]
    out = 0
    for i in range(1,16):
        gates.append(('CCX',out,i,16+i))
        out = 16+i
    cert = fair_summary(compile_joint(gates,out),4,4)
    assert cert.lower <= Fraction(1,65536) <= cert.upper
    assert 0 < cert.upper-cert.lower <= Fraction(1,4)
    for k in (1,4,16,64):
        for flip in (False,True):
            gates,out = interference(k,flip)
            cert = coherent_summary(gates,out,64)
            p = (1-Fraction(1,2**k))/4
            assert cert.lower == cert.upper == (1-p if flip else p)
    for _ in range(80):
        gates = []
        for _ in range(14):
            name = rng.choice(('H','X','CX','CCX'))
            gates.append((name,*rng.sample(range(5),{'H':1,'X':1,'CX':2,'CCX':3}[name])))
        out = rng.randrange(5)
        cert = coherent_summary(gates,out,4096)
        assert cert.lower == cert.upper == reference(gates,out)[0]
    print('120 cubic sums and 80 coherent circuits match exhaustive checks.')


if __name__=='__main__':
    clique_checks()
    different_dense_family()
    local_law_checks()
    order_and_width_checks()
    general_checks()
