"""Checks of factor discovery, phase-sensitive merging and the width of a cut."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import BudgetExceeded, random_circuit, reference
from commuting_core import compile_frame
from pauli_block_join import Factor, analyze, boundaries, components, contract, decide, local_factor, sector_bounds, solve


def cat_bank(m, flip=False):
    """Two shared random labels, m copies of the preceding three-wire obstruction."""
    if m < 1:
        raise ValueError('positive block count required')
    g = [('H',0),('H',1)]
    for j in range(1,m):
        g.extend([('CX',0,3*j),('CX',1,3*j+1)])
    for j in range(m):
        b,t = 3*j+1,3*j+2
        g.extend([('CX',b,t),('X',t)])
    for j in range(m):
        a,b,t = 3*j,3*j+1,3*j+2
        g.extend([('CCX',a,t,b),('CCX',a,b,t)])
    g.extend(('H',3*j) for j in range(m))
    g.extend(('CX',3*j,0) for j in range(1,m))
    if flip:
        g.append(('X',0))
    return g


def promised_grid(r):
    """Row and column paths joined at each site, with a common two-bit enable."""
    cells = 2*r*r
    h1,h2 = 5*cells,5*cells+1
    gates = [('H',h1),('H',h2)]
    def bell(q, s):
        gates.extend([('H',q),('CX',q,s)])
    for i in range(r):
        for j in range(r):
            a = 5*(i*r+j)
            other = 5*r*r+a
            bell(a,other)  # X parity of all a wires is initially +1.
            if j+1 < r:
                bell(a+2,a+6)
            if i+1 < r:
                bell(other+2,other+5*r+1)
    for k in range(cells):
        a,b,t,f,v = range(5*k,5*k+5)
        flag = ('CCX',h1,h2,f)
        control = ('CCX',a,f,v)
        gates.extend([flag,control,('CCX',v,t,b),('CCX',v,b,t),control,flag])
    gates.extend(('H',5*k) for k in range(cells))
    gates.extend(('CX',5*k,0) for k in range(1,cells))
    return gates


def hull(vectors):
    span = {0}
    for v in vectors:
        span |= {v ^ a for a in span}
    return span


def small_checks():
    rng = Random(12741)
    exact = reordered = 0
    for _ in range(180):
        n = rng.randrange(3,7)
        g = random_circuit(n,rng.randrange(3,27),rng)
        o,b = rng.randrange(n),rng.randrange(1 << n)
        truth = reference(g,o,b)[0]
        cert = solve(g,o,b,term_cap=128,state_cap=64)
        assert cert.lower <= truth <= cert.upper
        exact += cert.lower == cert.upper
        triples,M,initial = compile_frame(g,o,b)
        blocks = components(triples)
        if len(blocks) < 2:
            continue
        factors = [local_factor(block,M,4096) for block in blocks]
        rng.shuffle(factors)
        assert contract(factors,M,initial,64).probability == truth
        for cap in (1, 64):
            cert = sector_bounds(factors,M,initial,cap,2).certificate
            assert cert.lower <= truth <= cert.upper
            if cap == 64:
                assert cert.lower == cert.upper
        local = []
        for factor in factors:
            offsets = [x for x,_ in factor.terms]
            local.append([x ^ offsets[0] for x in offsets])
        _,widths = boundaries(factors)
        for i,w in enumerate(widths):
            past = hull(v for vs in local[:i] for v in vs)
            future = hull(v for vs in local[i:] for v in vs)
            assert len(past & future) == 1 << w
        reordered += 1
    assert exact > 150 and reordered > 0
    # Two commuting factors with a minus sign in their product in X-before-Z convention.
    f = [Factor({(1,2):1},1),Factor({(2,1):1},1)]
    assert contract(f,(3,0,1),0,1).probability == 1
    assert contract(list(reversed(f)),(3,0,1),0,1).probability == 1
    # X-only shared coordinate with two sectors and a spectator pinned in the Z basis.
    shared = [Factor({(1,2):1},1),Factor({(1,0):1},1)]
    for initial in range(4):
        conditioned = sector_bounds(shared,(0,0,-1),initial,1,2)
        assert conditioned.fair_mask == 1 and conditioned.completed == conditioned.total == 2
        assert conditioned.certificate.lower == conditioned.certificate.upper == 1-(initial>>1)
    assert solve([],98,1<<98).lower == 1
    aliases = [('H',7),('TOFFOLI',7,15,29),('CNOT',29,7)]
    assert solve(aliases,29,1<<15).lower == reference(aliases,29,1<<15)[0]
    print('180 independent statevector checks;',exact,'exact under caps;',reordered,'shuffled multi-block joins.')


def cat_checks():
    from joint_pauli_readout import decide as previous
    for m in (1,2,4,8,16,32,48):
        for flip in (False,True):
            g = cat_bank(m,flip)
            truth = Fraction(3 if flip else 1,4)
            result = analyze(g,term_cap=16,state_cap=2)
            assert result.probability == truth and result.blocks == m and result.largest_factor == 16
            assert result.max_width == (0 if m==1 else 3) and result.peak_states == (1 if m==1 else 2)
            if m <= 8:
                assert reference(g)[0] == truth
            if m in (8,32):
                assert previous(g).label == 'UNRESOLVED'
                print(3*m,'wires;',len(g),'gates; previous UNRESOLVED, blocks',truth)
    for term_cap,state_cap in ((1,10),(16,1)):
        assert solve(cat_bank(4),term_cap=term_cap,state_cap=state_cap).label == 'UNRESOLVED'
    assert decide(cat_bank(8),term_cap=16,state_cap=2).label == 'NO'
    assert decide([('X',0)]).label == 'YES'
    print('48 correlated blocks: 144 wires, 383/384 gates; exact on both promises.')


def grid_reference(r):
    """Count enabled-branch overlap of the actual Bell-pair input, avoiding any Pauli expansion."""
    gates = promised_grid(r)
    cells = 2*r*r
    pairs = []
    for gate in gates:
        if gate[0] == 'CCX':
            break
        if gate[0] == 'CX':
            pairs.append(gate[1:])
    support = {0}
    for a,b in pairs:
        support |= {x ^ (1<<a) ^ (1<<b) for x in support}
    def bank(x, reverse):
        for j in range(cells):
            a,b,t = range(5*j,5*j+3)
            if x >> a & 1:
                for c,d in (((b,t),(t,b)) if reverse else ((t,b),(b,t))):
                    x ^= ((x >> c)&1) << d
        return x
    measured = sum(1 << (5*j) for j in range(cells))
    hits = sum(bank(bank(x,False)^measured,True) in support for x in support)
    # Three inactive coin values have sign +1. The enabled branch has sign hits/|support|.
    return (1-Fraction(hits,len(support)))/8


def grid_checks():
    for r in (1,2,3,4,6):
        g = promised_grid(r)
        triples,M,bits = compile_frame(g,0)
        blocks = components(triples)
        assert len(blocks) == 2*r*r and all(len(b)==5 for b in blocks)
        factors = [local_factor(b,M,256) for b in blocks]
        assert max(len(f.terms) for f in factors) == 80
        _, widths = boundaries(factors)
        print('Grid side',r,'blocks',len(blocks),'largest final factor 80, ordered width',max(widths))
        if r < 3:
            p = contract(factors,M,bits,1024).probability
            assert p == grid_reference(r) and 0 <= p <= Fraction(1,4)
            if r==1:
                assert p == reference(g)[0]
            else:
                assert p == Fraction(15,128)
        if r >= 2:
            for flip in (False,True):
                circuit = g + ([('X',0)] if flip else [])
                expected = (Fraction(3,4),Fraction(1)) if flip else (Fraction(0),Fraction(1,4))
                cert = solve(circuit,state_cap=1)
                assert (cert.lower,cert.upper) == expected
                selected = sector_bounds(factors,(M[0],M[1],-M[2] if flip else M[2]),bits,1,2)
                assert selected.fair_mask == 3 << (10*r*r)
                assert selected.completed == 3 and selected.total == 4
                assert (selected.certificate.lower,selected.certificate.upper) == expected
            print('   one-state joins closed 3 of 4 sectors, certified both promises.')


if __name__ == '__main__':
    small_checks()
    cat_checks()
    grid_checks()
