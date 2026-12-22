"""Independent matrix, gate-statevector, meeting-cut and expansion controls."""
from fractions import Fraction
from random import Random

from sympy import Matrix, I, eye, zeros, kronecker_product, sqrt

from bqp_experiment_v5 import reference, random_circuit
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v69 import solve as old_sector
from cancellation_geometry_v75 import step
from conserved_weight import solve as old_weight
from conserved_weight_checks import witness, generate
from transported_charge import charge_bound, conserved_charges, solve, weight


def changed_basis(gates,n):
    prep,bulk = gates[:3*n],gates[3*n:]
    frame = [('H',q) for q in range(n) if q%4==1] + [('X',q) for q in range(n) if q%4==2]
    dressed = []
    for i in range(0,len(bulk),3):
        triple = bulk[i:i+3]
        footprint = {q for g in triple for q in g[1:]}
        local = [g for g in frame if g[1] in footprint]
        dressed += local[::-1]+triple+local
    return prep+frame, dressed, [('CCX',1,3,2)]


def copy_flag(m):
    # Target t is untouched until the last m gates. Every b receives the same flag.
    r,s,f,t = range(2*m,2*m+4)
    prep = [('H',r),('H',s)]+[('H',a) for a in range(m)]+[('CCX',r,s,f)]
    prep += [('CX',f,m+a) for a in range(m)]
    return prep,[('CCX',a,m+a,t) for a in range(m)],t


def single_axis_basis(n):
    xyz = {'X':Matrix([[0,1],[1,0]]),'Y':Matrix([[0,-I],[I,0]]),'Z':Matrix.diag(1,-1)}
    labels = [(q,axis) for q in range(n) for axis in 'XYZ']
    def lifted(q,axis):
        return kronecker_product(*(xyz[axis] if j==q else eye(2) for j in reversed(range(n))))
    return labels,[lifted(q,axis) for q,axis in labels]


def matrix_gate(g,n):
    name,*wires = g
    dim = 1<<n
    out = zeros(dim,dim)
    mask = sum(1<<q for q in wires[:-1])
    t = 1<<wires[-1]
    for word in range(dim):
        if name=='H':
            out[word & ~t,word] = 1/sqrt(2)
            out[word | t,word] = (-1 if word&t else 1)/sqrt(2)
        else:
            out[word ^ (t if word&mask==mask else 0),word] = 1
    return out


def subspace_checks():
    # Independent exact full matrices, enforcing each cut via orthogonal projection.
    n = 3
    labels,axes = single_axis_basis(n)
    cases = ([('H',0)], [('CX',0,1)]*2,
             [('CX',1,2),('CCX',0,2,1),('CX',1,2)],
             [('H',0),('CCX',0,1,2),('H',0)])
    for gates in cases:
        for cap in (1,3):
            current = axes[:]
            equations = []
            for gate in gates:
                u = matrix_gate(gate,n)
                current = [u*a*u.H for a in current]
                if cap==1:
                    defects = [a-sum((p*(p*a).trace()/8 for p in axes),zeros(8,8)) for a in current]
                    equations += list(zip(*(list(d) for d in defects)))
            equations += list(zip(*(list(a-p) for a,p in zip(current,axes))))
            eq = Matrix(equations)
            got = conserved_charges(gates,cap,wires=range(n))
            cols = [Matrix([v.get(key,0) for key in labels]) for v in got]
            assert all(eq*c==zeros(eq.rows,1) for c in cols)
            assert len(cols)==len(labels)-eq.rank()
            assert not cols or Matrix.hstack(*cols).rank()==len(cols)
    print("Eight exact full-matrix comparisons of the entire invariant space, including Y axes.")


def main():
    subspace_checks()
    rng = Random(1723)
    for n in range(3,7):
        for _ in range(10):
            gates = random_circuit(n,20,rng)
            initial,output = rng.randrange(1<<n),rng.randrange(n)
            cert = solve(gates,output,initial,width=n)
            assert cert.lower==cert.upper==reference(gates,output,initial)[0]
    print("40 arbitrary small gate lists at unrestricted weight matched statevector simulation.")
    for n in (4,5):
        for seed in range(4):
            start,bulk,tail = changed_basis(generate(n,10,seed),n)
            gate_list = start+bulk+tail
            assert solve(gate_list,2).lower==reference(gate_list,2)[0]==Fraction(11,16)
    # This bijection exchanges 110 and 001 (tuple order q0,q1,q2), then swaps q0,q1.
    change = [('CX',2,0),('CX',2,1)]
    carry = change+[('CCX',0,1,2)]+change[::-1]+[('CX',0,1),('CX',1,0),('CX',0,1)]
    learned = conserved_charges(carry,2)
    assert len(learned)==1
    base = learned[0][0,'Z']
    assert learned[0]=={(0,'Z'):base,(1,'Z'):base,(2,'Z'):2*base}
    gate_list = [('H',0),('H',1)]+carry
    cert = charge_bound(gate_list,2)
    assert (cert.lower,cert.upper,cert.label)==(0,Fraction(1,2),"NO")
    assert solve(gate_list,2).lower==reference(gate_list,2)[0]==Fraction(1,4)
    print("Unequal weights 1,1,2 discovered; conserved-expectation bound [0,1/2], exact p=1/4.")
    gates = witness()
    observed = conserved_charges(gates[60:],2)
    assert len(observed)==1 and set(observed[0])=={(q,'Z') for q in range(20)}
    assert len(set(observed[0].values()))==1 and solve(gates,width=2).lower==Fraction(1,4)
    start,bulk,tail = changed_basis(gates,20)
    learned = conserved_charges(bulk,2)
    assert len(learned)==1
    factor = learned[0][0,'Z']
    assert learned[0]=={(q,'X' if q%4==1 else 'Z'):factor*(-1 if q%4==2 else 1) for q in range(20)}
    modified = start+bulk+tail
    try:
        old_weight(modified,2)
    except Unsupported:
        pass
    else:
        raise AssertionError("old weight checker accepted a coherent suffix")
    cert = solve(modified,2)
    assert cert.lower==cert.upper==Fraction(11,16) and cert.cut==len(modified)-1
    terminal = {(0,1<<q):Fraction(1) for q in range(20)}
    for gate in modified[60:]:
        terminal = step(terminal,gate)
    assert max(map(weight,terminal))>1
    obs = {(0,1<<2):Fraction(1)}
    for g in reversed(bulk+tail):
        obs = step(obs,g)
        if max(map(weight,obs))>3:
            break
    else:
        raise AssertionError("standalone backward propagation stayed within the cap")
    print("Original weight recovered. Coherent example:",len(modified),"gates, cut",cert.cut,"p =",cert.lower)
    for m in range(1,6):
        prep,bank,t = copy_flag(m)
        gates = prep+bank
        assert reference(gates,t)[0]==Fraction(1,8)
        full_charge = {(0,1<<q):Fraction(1) for q in range(2*m+4)}
        for gate in prep:
            full_charge = step(full_charge,gate)
        for j,gate in enumerate(bank,1):
            full_charge = step(full_charge,gate)
            assert sum(bool(z & (1<<t)) for x,z in full_charge)==4**j
        obs = {(0,1<<t):Fraction(1)}
        for j,g in enumerate(reversed(bank),1):
            obs = step(obs,g)
            assert len(obs)==4**j and max(map(weight,obs))==2*j+1
    prep,bank,t = copy_flag(80)
    old = old_sector(prep+bank,t)
    assert old.label=="NO"
    try:
        solve(prep+bank,t,width=3)
    except Unsupported:
        pass
    else:
        raise AssertionError("unexpected low-weight cut")
    print("Exact expansion counts for five banks; older solver on 80 switches:",old.method,old.lower,old.upper)


if __name__=='__main__':
    main()
