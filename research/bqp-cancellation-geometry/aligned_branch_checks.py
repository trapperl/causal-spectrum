"""Exact checks of the affine hull, recovered shifts, and the older branch methods."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import bitlist, parity, reference
from cancellation_geometry_v9 import mul, value
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import walsh
from cancellation_geometry_v46 import random_chart
from cancellation_geometry_v60 import readout_branches
from cancellation_geometry_v63 import projection as affine_projection
from cancellation_geometry_v64 import projection, bipartite
from cancellation_geometry_v65 import certificate as doubled
from cancellation_geometry_v66 import solve as old_gate_solve
from quartic_readout_checks import gates_for
from aligned_branch_decision import alignment, hull_mass, solve, solve_phases


def rewrite(phase, rows):
    result = set()
    for monomial in phase:
        term = {0}
        for bit in bitlist(monomial):
            term = mul(term, set(bitlist(rows[bit.bit_length()-1])))
        result.symmetric_difference_update(term)
    return result


def source(m):
    first, second = {3}, {3}
    for i in range(m):
        shift = 2+3*i
        first.add(7 << shift)
        second.add(3 | (3 << shift))
    return 3*m+2, first, second, 2


def strict_example():
    a,b,x,y,u,v,h = [1<<i for i in range(7)]
    first = {a|x|y, u|v|h, b|a, b|v|h}
    q = {u|v, h}
    weight = {a} ^ mul({a},q) ^ mul(q,{x})
    return 7, first, mul({b},weight), b


def shared_switch(m):
    a,b,x,y = (1,2,4,8)
    q = {3 << (4+2*i) for i in range(m)}
    left = mul({x},q ^ {a|y})
    t = 1 << 4
    first = left ^ mul({b},derivative(left,t) ^ {a})
    weight = mul({a},q ^ {0}) ^ mul({x},q)
    return 4+2*m, first, mul({b},weight), b


def check_rewrites(case, target, interval, rng, reps):
    n,f,g,s = case
    for rep in range(reps):
        rows, dual = random_chart(n,rng) if rep else ([1<<i for i in range(n)],)*2
        mask = 0
        for bit in bitlist(s):
            mask ^= rows[bit.bit_length()-1]
        fp,gp = rewrite(f,rows),rewrite(g,dual)
        for flip in (False, True):
            gates,output = gates_for(n,fp,gp,mask,flip)
            ans = solve(gates,output)
            expected = 1-target if flip else target
            assert (ans.lower,ans.upper) == ((1-interval[1],1-interval[0]) if flip else interval)
            assert ans.label == ('YES' if flip else 'NO')
            assert reference(gates,output)[0] == expected
    return 2*reps


def run():
    rng = Random(66319)
    for m in (1,2,3,4):
        n,first,second,s = source(m)
        f = {7 << (3*i) for i in range(m)}
        q = {3 << (3*i) for i in range(m)}
        assert affine_projection(f,q,3*m) is None
        proj = projection(f,q,3*m)
        assert proj is not None and bipartite(proj.edges,len(proj.forms))
        assert doubled(f,q,3*m).expectation == Fraction(3,4)**m
        gates,output = gates_for(n,first,second,s)
        try:
            old_gate_solve(gates,output)
        except Unsupported:
            pass
        else:
            raise AssertionError('historical cubic input check unexpectedly passed')
    print('original family, reduced Round 65 expectations: 3/4, 9/16, 27/64, 81/256')
    runs = check_rewrites(source(2), Fraction(7,64), (Fraction(0),Fraction(1,2)),rng,5)
    example = strict_example()
    n,first,second,s = example
    h,(left,right) = readout_branches(first,second,n,s)
    t,l = alignment(left,right,n-1)
    assert t and l and (left^right^derivative(left,t)) in ({l}, {0,l})
    for branch in (left,right):
        assert all(walsh([1-2*value(branch,x) for x in range(1<<(n-1))]))
    vals = [value(h,w) for w in range(1<<(n-1))]
    for mask in range(1,1<<(n-1)):
        for bit in (0,1):
            assert {v for w,v in enumerate(vals) if parity(w&mask)==bit} == {0,1}
    runs += check_rewrites(example,Fraction(5,16),(Fraction(1,8),Fraction(5,8)),rng,7)
    for m in (1,2):
        runs += check_rewrites(shared_switch(m),Fraction(1,4),
                               (Fraction(1,8),Fraction(5,8)),rng,3)
    for m in (4,8):
        n, f, g, s = shared_switch(m)
        assert solve_phases(f,g,n,s).label=='NO'
    print('original, translated and shared-switch gate statevector checks:',runs)
    print('translated example: full Fourier support, all single-parity cells mixed, exact 5/16')
    # Independent hull check by enumerating true points and every parity equation.
    hits = 0
    for n in (3,4,5):
        size = 1<<n
        for _ in range(16):
            phase = {m for m in range(size) if m.bit_count()<=3 and rng.randrange(4)==0}
            bad = {m for m in range(size) if rng.randrange(8)==0}
            marked = [w for w in range(size) if value(bad,w)]
            hull = set(range(size)) if marked else set()
            for mask in range(1,size):
                values = {parity(w&mask) for w in marked}
                if len(values)==1:
                    hull &= {w for w in range(size) if parity(w&mask) in values}
            amps = walsh([1-2*value(phase,w) for w in range(size)])
            assert hull_mass(bad,phase,n)==Fraction(sum(amps[w]**2 for w in hull),size**2)
            hits += 1
    print('independent affine-hull mass checks:',hits)
    # A nonalignable pair: left is zero, right genuinely quadratic.
    assert alignment(set(),{3},2) is None
    assert solve_phases({7},{7},3,4).label=='UNRESOLVED'


if __name__=='__main__':
    run()
