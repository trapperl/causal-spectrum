"""Gate-level promise checks, independent row sums, and cross-rank controls."""
from fractions import Fraction
from random import Random
from unittest.mock import patch

from affine_branch_expansion import Plan
from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import value
from promise_grid import mask_certificate, _parity_mean, patch_interval, rank_interval
from residual_summaries import Group, cut_ranks
from shared_value_messages import decide, solve


def grid(side, masked, flip=False, reorder=False):
    n = side*side
    seeds = 2*n+2*int(masked)
    vertices = list(range(n))
    edges = [(i, i+1) for i in vertices if i%side+1<side]
    edges += [(i, i+side) for i in vertices if i+side<n]
    order = list(range(seeds))
    if reorder:
        rng = Random(337+side)
        rng.shuffle(edges)
        rng.shuffle(vertices)
        rng.shuffle(order)
    gates = [('H', i) for i in order]
    gates += [('CCX', 2*i, 2*i+1, seeds+i) for i in vertices]
    out = seeds+n
    gates += [('CCX', seeds+i, seeds+j, out) for i,j in edges]
    if masked:
        gates.extend([('CCX', 2*n, 2*n+1, out+1), ('CCX', out, out+1, out+2)])
        out += 2
    if flip:
        gates.append(('X', out))
    return gates,out


def row_probability(m):
    size = 1 << m
    row_weights = [3**(m-row.bit_count()) * (-1)**((row & (row>>1)).bit_count())
                   for row in range(size)]
    counts = [1]+[0]*(size-1)
    for _ in range(m):
        counts = [w*sum(c*(-1)**((prev & row).bit_count()) for prev,c in enumerate(counts))
                  for row,w in enumerate(row_weights)]
    return (1-Fraction(sum(counts),4**(m*m)))/2


def grid_checks():
    for m in (1,2,3,4,5,6,10):
        exact = row_probability(m) if m<=6 else None
        for flip in (False,True):
            for masked in (True,False):
                gates,out = grid(m, masked, flip, reorder=True)
                cert = decide(gates,out)
                if exact is not None:
                    p = exact/4 if masked else exact
                    p = 1-p if flip else p
                    assert cert.lower <= p <= cert.upper
                    if m<=2:
                        assert reference(gates,out)[0] == p
                if masked:
                    assert (cert.lower,cert.upper) == ((Fraction(3,4),1) if flip else (0,Fraction(1,4)))
                elif m>=4:
                    assert cert.label == 'GAP' and cert.method == 'induced bipartite parity bound'
                    bias = Fraction(36605 if m==4 else 32147,131072)
                    assert (cert.lower,cert.upper) == ((1-bias)/2,(1+bias)/2)
                else:
                    assert cert.lower == cert.upper and cert.label == ('YES' if flip else 'NO')
    for m in (32,64,128):
        gates,out = grid(m, True, reorder=True)
        with patch('promise_grid.compile_joint', side_effect=AssertionError('priced grid parity')):
            assert decide(gates,out).upper == Fraction(1,4)
    for flip in (False,True):
        gates,out = grid(3,True,flip)
        cert = solve(gates,out,branch_budget=1)
        assert cert.label == ('YES' if flip else 'NO')
        assert cert.method == 'untouched fair conjunction factors'
    assert row_probability(2) == Fraction(9,64)
    assert row_probability(3) == Fraction(1191,4096)
    assert row_probability(4) == Fraction(3387729,8388608)
    print('Masked grid through side 128; unmasked radius-four certificates through side 10.')
    print('Independent exact row counts through side 6 agree.')


def mask_controls():
    # A marginal bound remains valid when another guard copies the first mask bit.
    gates = [('H',3),('CX',3,0),('H',7),('CCX',0,3,9),('CCX',9,7,11)]
    for flip in (False, True):
        circuit = gates+([('X',11)] if flip else [])
        cert = mask_certificate(circuit,11)
        p = reference(circuit,11)[0]
        assert cert.lower <= p <= cert.upper and p == (Fraction(3,4) if flip else Fraction(1,4))
    # A second write to *both* prospective guards invalidates the simple certificate.
    gates = [('H',0),('H',1),('H',0),('X',1),('CCX',0,1,2)]
    assert mask_certificate(gates,2) is None


def rank_checks():
    rng = Random(10177)
    for _ in range(100):
        n = 7
        axes = [1<<i for i in range(n)]
        ps = [rng.choice((Fraction(1,4),Fraction(1,2),Fraction(3,4))) for _ in axes]
        groups = [Group(x, ((0,p.denominator-p.numerator),(x,p.numerator))) for x,p in zip(axes,ps)]
        phase = {term for term in range(1<<n) if term.bit_count()<=2 and rng.random()<0.3}
        exact = sum((-1)**value(phase,v) * weight for v,weight in assignments(axes,ps))
        rank = max(cut_ranks(phase,groups))
        assert abs(exact) <= Fraction(15,16)**rank
        mean,err = _parity_mean(phase,groups,Fraction(1,16))
        assert err==0 and mean==exact
    k = 48
    axes = [1<<i for i in range(2*k)]
    groups = [Group(x, ((0,3),(x,1))) for x in axes]
    matching = {axes[i]|axes[k+i] for i in range(k)}
    with patch('promise_grid.residual_sum', side_effect=AssertionError('expanded high-rank table')):
        center,err = _parity_mean(matching,groups,Fraction(1,16))
    assert center==0 and Fraction(7,8)**k <= err == Fraction(15,16)**k
    gates = [('H',i) for i in range(4*k)]
    gates += [('CCX',2*i,2*i+1,4*k+i) for i in range(2*k)]
    gates += [('CCX',4*k+i,5*k+i,6*k) for i in range(k)]
    with patch('promise_grid.residual_sum', side_effect=AssertionError('expanded gate table')):
        cert = decide(gates,6*k)
    p_bare = (1-Fraction(7,8)**k)/2
    assert cert.method == 'cut-rank promise interval' and cert.label == 'GAP'
    assert cert.lower <= p_bare <= cert.upper
    guards = (matching, {axes[0]})
    plan = Plan(0, (), guards, 3, 0)
    lo,hi = rank_interval(plan,groups,4)
    # Conditional on z_0=1, the first edge is the other endpoint (sign mean 1/2).
    p = (1-Fraction(1,2)*Fraction(7,8)**(k-1))/8
    assert lo <= p <= hi and hi-lo <= Fraction(1,4)
    # Nonexact finite-field mask schedule with repeated guards on two bits.
    plan = Plan(0,(),tuple(({1|2} if i%2 else {1}) for i in range(13)),(1<<13)-1,0)
    lo,hi = rank_interval(plan,[Group(x,((0,3),(x,1))) for x in (1,2)],2)
    assert lo <= Fraction(1,16) <= hi and hi-lo <= Fraction(1,2)
    print('Rank damping checked on 100 weighted quadratics, a rank-48 matching and joint masks.')


def assignments(axes, ps):
    pairs = [(0,Fraction(1))]
    for axis,p in zip(axes,ps):
        pairs = [(v,w*(1-p)) for v,w in pairs]+[(v|axis,w*p) for v,w in pairs]
    return pairs


def patch_controls():
    # Every pair of affine twists, compared to its exact untwisted bilinear bias.
    axes = [1<<i for i in range(6)]
    ps = [Fraction(j,8) for j in (2,3,4,2,4,3)]
    phase = {axes[i]|axes[3+j] for i,j in ((0,0),(0,2),(1,0),(1,1),(2,1),(2,2))}
    law = list(assignments(axes,ps))
    base = sum(w*(-1)**value(phase,v) for v,w in law)
    probabilities = dict(zip(axes,ps))
    for linear in range(1<<6):
        twisted = phase | {a for a in axes if a&linear}
        mean = sum(w*(-1)**value(twisted,v) for v,w in law)
        cert = patch_interval(twisted,probabilities)
        assert abs(mean)<=base and cert.lower <= (1-mean)/2 <= cert.upper
    assert patch_interval({3,5,6},{1:Fraction(1,4),2:Fraction(1,4),4:Fraction(1,4)}) is None


if __name__=='__main__':
    grid_checks()
    mask_controls()
    rank_checks()
    patch_controls()
