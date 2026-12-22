"""Independent checks of shared-bit tables, exact moments and circuit probabilities."""
from fractions import Fraction
from random import Random

from affine_branch_expansion import solve as previous
from bqp_experiment_v5 import reference
from joint_pattern import compile_joint
from shared_value_messages import Conditioned, coherent, fair_model, prepare, solve
from weighted_conditioning_checks import make_circuit


def products(k, layout, flip=False):
    # z_i=a_i*b_i. Sum products of neighboring z's into one accumulator.
    pairs = [(0,i) for i in range(1,k)] if layout == 'star' else [(i,i+1) for i in range(k-1)]
    if layout == 'clique':
        pairs = [(i,j) for i in range(k) for j in range(i+1,k)]
    if layout == 'ring':
        pairs.append((k-1,0))
    gated = layout != 'star'
    seeds = 2*k + 2*int(gated)
    gates = [('H',i) for i in range(seeds)]
    gates.extend(('CCX',2*i,2*i+1,seeds+i) for i in range(k))
    out = seeds+k
    for i, j in pairs:
        gates.append(('CCX',seeds+i,seeds+j,out))
    if gated:
        gates.extend([('CCX',2*k,2*k+1,out+1), ('CCX',out,out+1,out+2)])
        out += 2
    if flip:
        gates.append(('X',out))
    return gates,out


def path_probability(k, ring):
    # Count the physical seed pairs directly. Three choices give z=0, one gives z=1.
    sign = 0
    for first, ways in enumerate((3,1)):
        counts = [0,0]
        counts[first] = ways
        for _ in range(1,k):
            left, right = counts
            counts = [3*(left+right), left-right]
        sign += counts[0] + (-1 if ring and first else 1)*counts[1]
    return (1-Fraction(sign,4**k))/8


def interference(k, flip=False):
    # Phase (-1)^(a * sum_i u_i v_i) followed by H(a) and an independent output mask.
    mask = 2*k+1
    gates = [('H',i) for i in range(mask+1)]
    for i in range(k):
        u, v = 2*i+1, 2*i+2
        gates.extend([('H',v),('CCX',0,u,v),('H',v)])
    gates.extend([('H',0),('CCX',0,mask,mask+1)])
    if flip:
        gates.append(('X',mask+1))
    return gates, mask+1


def fair_checks():
    for layout in ('star','path','ring'):
        for k in (3,4,8,32,64):
            for flip in (False, True):
                g,o = products(k,layout,flip)
                p = (1-Fraction(1,2**(k-1)))/8 if layout=='star' else path_probability(k,layout=='ring')
                expected = 1-p if flip else p
                m, moment, _ = fair_model(compile_joint(g,o), budget=16)
                if layout == 'ring' and k>4:
                    assert isinstance(m,Conditioned) and m.residual.max_pins <= 2
                else:
                    assert m.max_pins <= (k if layout=='ring' else 2)
                assert moment(0) == 1
                cert = solve(g,o,branch_budget=16)
                assert cert.lower == cert.upper == expected
                if k <= 4:
                    assert reference(g,o)[0] == expected
                if k >= 8:
                    assert previous(g,o).label == 'UNRESOLVED'
    print('Both polarities of stars, paths, and rings through 64 products: exact.')
    k = 12
    g,o = products(k,'clique')
    m,_,_ = fair_model(compile_joint(g,o), budget=16)
    assert m is None
    assert coherent(g,o,2*len(g)+1).label == 'UNRESOLVED'
    cert = solve(g,o)
    print('Dense 12-product control: exact through the residual-function route.')
    # Number of active bits modulo four determines the parity of all active pairs.
    counts = [1,0,0,0]
    for _ in range(k):
        counts = [3*counts[j]+counts[(j-1)%4] for j in range(4)]
    expected = Fraction(counts[2]+counts[3],4**(k+1))
    assert cert.lower == cert.upper == expected


def coherent_checks():
    for k in (1,2,4,16,64):
        for flip in (False,True):
            g,o = interference(k,flip)
            p = (1-Fraction(1,2**k))/4
            expected = 1-p if flip else p
            cert = solve(g,o)
            assert cert.lower == cert.upper == expected
            if k<=4:
                assert reference(g,o)[0] == expected
    print('Interfering phase family through 64 pairs: exact for both output polarities.')


def random_checks():
    rng = Random(2564)
    for n in range(9):
        for _ in range(25):
            support = {t for t in range(1<<n) if t.bit_count()<=3 and rng.random()<0.22}
            plan = prepare(support,(1<<n)-1)
            phase = {t for t in support if rng.getrandbits(1)}
            assert plan.gap(phase) == sum((-1)**sum(x&t==t for t in phase) for x in range(1<<n))
    for r in (2,3):
        gates,out = make_circuit(r, selector_width=2, nonlinear=True)
        _,moment,_ = fair_model(compile_joint(gates,out), budget=1024)
        assert moment(0) == 1
        for mask in range(1, 1 << r):
            assert moment(mask) == Fraction((-1)**mask.bit_count(),16)
    for _ in range(120):
        gates = []
        for _ in range(17):
            name = rng.choice(('X','CX','CCX','H'))
            arity = {'X':1,'H':1,'CX':2,'CCX':3}[name]
            gates.append((name,*rng.sample(range(6),arity)))
        out = rng.randrange(6)
        p = reference(gates,out)[0]
        cert = coherent(gates,out,1024)
        assert cert.lower == cert.upper == p
        cert = solve(gates,out,branch_budget=1024)
        assert cert.lower <= p <= cert.upper
    print('225 signed polynomials and 120 mixed-Hadamard gate lists matched exhaustive oracles.')


if __name__=='__main__':
    fair_checks()
    coherent_checks()
    random_checks()
