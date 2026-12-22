"""Independent Fourier, statevector, old-portfolio and exact obstruction checks."""
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import anti, parity, random_circuit, reference
from cancellation_geometry_v9 import value
from cancellation_geometry_v75 import step
from joint_pauli_readout import Readout, combine, decide, echelon, periods, product_word, pull, solve, syndrome
from local_basis_readout import decide as previous


def expansion(readout):
    """Independent small-rank oracle: all joint eigenvalue labels and Walsh coefficients."""
    size = 1 << len(readout.axes)
    result = {}
    for m in range(size):
        total = sum((-1)**(value(readout.poly,y) ^ parity(m & y)) for y in range(size))
        if total:
            x,z,s = product_word(readout.axes,m)
            result[x,z] = Fraction(s*total,size)
    return result


def algebra_checks():
    rng = Random(911)
    accepted = blocked = 0
    for i in range(160):
        n = rng.randrange(3,6)
        rank = rng.randrange(n+1)
        axes = tuple((0,1 << j, rng.choice((-1,1))) for j in range(rank))
        # Make inessential directions fairly frequent, including joint affine parities.
        f = {m for m in range(1 << rank) if m.bit_count() <= 3 and rng.randrange(5)==0}
        if i % 3 == 0:
            f = {1 << j for j in range(rank)}
        r = Readout(axes, frozenset(f))
        ds = periods(r.poly, rank)
        exhaustive = {u for u in range(1 << rank)
                      if all(value(f,x) == value(f,x^u) for x in range(1 << rank))}
        assert exhaustive == {combine(ds,k) for k in range(1 << len(ds))}
        reduced = r.minimal()
        assert len(reduced.axes) == rank-len(ds) and expansion(reduced) == expansion(r)
        dense = expansion(reduced)
        for _ in range(12):
            name = rng.choice(('H','X','CX'))
            gate = (name, *rng.sample(range(n),2 if name=='CX' else 1))
            reduced = pull(reduced,gate,n)
            dense = step(dense,gate)
        assert dense == expansion(reduced)
        gate = ('CCX',*rng.sample(range(n),3))
        after = pull(reduced,gate,n)
        if after is None:
            blocked += 1
        else:
            accepted += 1
            assert expansion(after) == step(dense,gate)
    assert accepted and blocked
    print('160 exact period-space and minimality checks;',accepted,'successful Toffoli identities;',blocked,'rank stops.')


def small_circuits():
    rng = Random(1894)
    exact = informative = 0
    for _ in range(180):
        n = rng.randrange(3,7)
        gates = random_circuit(n,rng.randrange(4,30),rng)
        o,b = rng.randrange(n),rng.randrange(1 << n)
        truth = reference(gates,o,b)[0]
        cert = solve(gates,o,b,exact=True)
        assert cert.lower <= truth <= cert.upper
        exact += cert.lower == cert.upper
        informative += cert.lower > 0 or cert.upper < 1
    assert solve([],99,1 << 99).lower == 1
    print('180 gate-list statevector checks;',exact,'exact;',informative,'informative.')


def bank(m, flip=False):
    """Paired controls, a shared X-basis cat, and noncommuting controlled flips."""
    if m < 2 or m % 2:
        raise ValueError('m must be positive even')
    gates = []
    for j in range(0,m,2):
        gates.extend([('H',2*j),('CX',2*j,2*j+2)])  # Bell-pair the a controls.
    gates.extend(('H',2*j+1) for j in range(m))
    gates += [('H',2*m)]+[('CX',2*m,2*m+j) for j in range(1,m)]
    gates.extend(('H',2*m+j) for j in range(m))  # Equal fair X bits on the targets.
    gates.extend(('H',q) for q in range(3*m,5*m))
    for j in range(m):
        a,b = 2*j,2*j+1
        gates += [('CX',a,b),('CCX',3*m+2*j,3*m+2*j+1,a),('CX',a,b),
                  ('CCX',a,b,2*m+j)]
    gates.extend(('H',q) for q in range(2*m))
    gates.extend(('CX',q,0) for q in range(1,2*m))
    if flip:
        gates.append(('X',0))
    return gates


def witness_checks():
    first = pull(Readout(((3,0,1),),frozenset({1})),('CCX',0,1,2),3)
    assert first.axes == ((3,0,1),(0,3,1),(4,0,1))
    assert first.poly == {1,4,6}
    for m in (2,4,8,12):
        for complement in (False,True):
            g = bank(m,complement)
            expected = Fraction(3 if complement else 1,4)
            cert = solve(g,exact=True)
            assert cert.lower == cert.upper == expected
            if m <= 4:
                assert reference(g,0,max_states=1 << 20)[0] == expected
            if m >= 8:
                old = previous(g)
                assert old.label == 'UNRESOLVED'
                assert decide(g).label == ('YES' if complement else 'NO')
                print(5*m,'wires;',len(g),'gates; previous',old.label,'joint',expected)
    # Two overlapping Toffolis: the unique Pauli expansion contains an anticommuting pair.
    readout = {(1,0):Fraction(1)}
    for g in [('CCX',0,1,2),('CCX',0,2,1)]:
        readout = step(readout,g)
    assert readout[(1,4)] == readout[(5,0)] == Fraction(1,4)
    assert anti((1,4),(5,0))
    one = Readout(((1,0,1),),frozenset({1}))
    assert pull(pull(one,('CCX',0,1,2),3),('CCX',0,2,1),3) is None
    for m in range(1,4):
        n = 3*m
        def packed(labels):
            x = sum(w[0] << (3*j) for j,w in enumerate(labels))
            z = sum(w[1] << (3*j) for j,w in enumerate(labels))
            return (x << n) | z
        span = echelon(packed(labels) for labels in product(readout,repeat=m))
        words = [(v >> n, v & ((1 << n)-1)) for v in span.values()]
        assert len(words) == 5*m+1
        assert len(echelon(syndrome(w,words) for w in words)) == 4*m+2
    print('Three-wire obstruction: X_a Z_t and X_a X_t each have coefficient +1/4.')


if __name__ == '__main__':
    algebra_checks()
    small_circuits()
    witness_checks()
