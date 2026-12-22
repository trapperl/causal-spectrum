"""Exact projector comparisons and gate-level controls for quadratic_sector."""
from fractions import Fraction
from pathlib import Path
from random import Random

import argparse
import json

import numpy as np

from bqp_experiment_v5 import echelon, prefix_symmetries, random_circuit, reference, substitute
from cancellation_geometry_v9 import value
from conserved_weight_checks import generate, witness
from quadratic_sector import decide, quadratic_cuts, reduce_sector, solve
from transported_charge_checks import copy_flag


def projector_checks():
    n,d = 3,8
    rng = Random(1870)
    terms = [0,1,2,4,3,5,6]
    for case in range(16):
        clifford = [('H',q) for q in range(n)]
        for _ in range(13):
            kind = rng.choice(('H','CX','X'))
            clifford.append((kind,*rng.sample(range(n),2 if kind=='CX' else 1)))
        history,_,_ = prefix_symmetries(clifford,0,case%d)
        gens = [row for _,row in history[-1]][:case%4]
        subgroup = echelon(gens,n)
        # Integer numerator of the joint +1 projector. No orbit/rank formulas used.
        projector = np.eye(d,dtype=np.int64)
        for x,z,s in gens:
            pauli = np.zeros((d,d),dtype=np.int64)
            for v in range(d):
                pauli[v^x,v] = s*(-1)**((z&v).bit_count()%2)
            projector = (np.eye(d,dtype=np.int64)+pauli) @ projector
        assert np.array_equal(projector @ projector,(1<<len(gens))*projector)
        weights = list(map(int,(projector**2) @ np.arange(1,d+1)))
        def moment(mask):
            return Fraction(sum(w*(-1)**((mask&i).bit_count()%2) for i,w in enumerate(weights)),
                            sum(weights))
        for t in range(1<<len(terms)):
            poly = {v for j,v in enumerate(terms) if t>>j&1}
            signs = np.array([1-2*value(poly,y) for y in range(d)])
            compressed = projector @ (signs[:,None]*projector)
            eigenvalues = set()
            for j in range(d):
                if projector[j,j]:
                    num,den = int(compressed[j,j]), int(projector[j,j])<<len(gens)
                    assert np.array_equal(compressed[:,j]*projector[j,j],projector[:,j]*num)
                    eigenvalues.add(Fraction(num,den))
            sector = reduce_sector(poly,subgroup,n)
            assert sector.bounds()==((1-max(eigenvalues))/2,(1-min(eigenvalues))/2)
            p = Fraction(sum(w for v,w in enumerate(weights) if value(poly,v)),sum(weights))
            assert sector.probability(moment,1024)==p
    print("2,048 exact projector comparisons, including mixed code states and signed parity moments.")


def synthesize(poly,target):
    gates = []
    for term in sorted(poly):
        bits = [q for q in range(term.bit_length()) if term>>q&1]
        gates.append((('X','CX','CCX')[len(bits)],*bits,target))
    return gates


def hidden_copy(m):
    prep,bank,t = copy_flag(m)
    form = {1<<a | 1<<b for _,a,b,_ in bank}
    rng = Random(833)
    mixer = [('CX',*rng.sample(range(t),2)) for _ in range(6*t)]
    for _,a,b in mixer:
        form = substitute(form,1<<b,{1<<b,1<<a})
    return prep+mixer,synthesize(form,t),t


def overlapping(m):
    # e_i = AND of distinct fair inputs, b_i=e_i+e_(i+1), with final b=e.
    k = (m-1).bit_length()+2
    payload = list(range(m))
    nxt = m
    instructions,flags,helpers = [],[],[]
    for _ in range(m):
        coins = list(range(nxt,nxt+k))
        nxt += k
        helpers.extend(coins)
        flag = coins[0]
        for coin in coins[1:]:
            instructions.append(('CCX',flag,coin,nxt))
            flag = nxt
            nxt += 1
        flags.append(flag)
    prep = [('H',q) for q in payload+helpers]+instructions
    prep += [('CX',flags[j+1],flags[j]) for j in range(m-1)]
    bank = [('CCX',q,flag,nxt) for q,flag in zip(payload,flags)]
    return prep,bank,nxt,k


def at_cut(prep,suffix,t):
    gates = prep+suffix
    history,n,_ = prefix_symmetries(gates,t,0)
    poly = dict(quadratic_cuts(gates,t))[len(prep)]
    return reduce_sector(poly,history[len(prep)],n)


def examples():
    prep,bank,t = copy_flag(80)
    for flip,truth in (([],Fraction(1,8)),([('X',t)],Fraction(7,8))):
        result = solve(prep+bank+flip,t,moment_budget=0)
        exact = solve(prep+bank+flip,t,prefer_exact=True)
        assert (result.lower,result.upper)==((0,Fraction(1,2)) if not flip else (Fraction(1,2),1))
        assert exact.lower==exact.upper==truth
    print("80-switch bank: both promise labels by symmetry, exact p=1/8 and 7/8 with refinement.")
    prep,bank,t = hidden_copy(10)
    hidden = at_cut(prep,bank,t)
    assert hidden.bounds()==(0,Fraction(1,2)) and len(hidden.equations)==1
    assert hidden.equations[0][0].bit_count()>1
    assert solve(prep+bank,t,prefer_exact=True).lower==Fraction(1,8)
    print("Encoded 10-switch bank:",len(prep)+len(bank),"gates; the surviving parity has",
          hidden.equations[0][0].bit_count(),"physical wires.")
    for m in (1,2,24):
        prep,bank,t,k = overlapping(m)
        reduced = at_cut(prep,bank,t)
        assert len(reduced.equations)==m and reduced.bounds()==(0,Fraction(1,2))
        got = solve(prep+bank,t,moment_budget=0)
        assert got.label=="NO"
        expected = (1-(1-Fraction(1,1<<k))**m)/2
        assert expected<=Fraction(1,8)
        if m<3:
            assert expected==reference(prep+bank,t)[0]
        else:
            print("24 overlapping guards:",t+1,"wires,",len(prep+bank),"gates,",
                  "exact analytic p =",float(expected),"; no sector enumeration.")
    # Two genuinely possible promises on the same prefix-code information.
    for flip,p in ((False,Fraction(5,16)),(True,Fraction(11,16))):
        prep = [('H',q) for q in range(5)]+[('CCX',0,1,5),('CCX',5,2,6)]
        if flip:
            prep += [('X',6)]
        tail = [('CCX',3,4,6)]
        sector = at_cut(prep,tail,6)
        assert sector.bounds()==(Fraction(1,4),Fraction(3,4))
        assert sector.pairs==1 and not sector.equations
        from cancellation_geometry_v75 import prefix_mean
        assert sector.probability(lambda mask:prefix_mean(prep,mask,0),2)==p
        assert reference(prep+tail,6)[0]==p
    print("Same sharp interval [1/4,3/4] with opposite promised answers; one parity distinguishes them.")


def guarded_mix(n=14):
    core = generate(n,64,411)
    a,b,t = 3*n,3*n+n//2,4*n
    prep = core+[('H',a+i) for i in range(n//2)]
    prep += [('CCX',2*i,2*i+1,b+i) for i in range(n//2)]
    bank = [('CCX',a+i,b+i,t) for i in range(n//2)]
    return prep+bank,t


def mixed_reference(gates,n,t):
    # Trace the unused preparation helpers, then execute the actual reversible
    # gates on every weighted data string and every fresh payload assignment.
    words = np.arange(1<<n,dtype=np.uint64)
    weights = np.array([3**(n-y.bit_count()) for y in range(1<<n)],dtype=np.int64)
    def execute(state,sequence):
        for name,*qs in sequence:
            assert name in ('CX','CCX')
            controls = sum(1<<q for q in qs[:-1])
            state ^= ((state & controls)==controls).astype(np.uint64) << qs[-1]
    first = next(i for i in range(3*n,len(gates)) if gates[i][0]=='H')
    execute(words,gates[3*n:first])
    payload = n//2
    total = 0
    for u in range(1<<payload):
        state = words | (u<<(3*n))
        execute(state,gates[first+payload:])
        total += int(weights[state & (1<<t)!=0].sum())
    return Fraction(total,4**n * (1<<payload))


def method_checks():
    original = witness()
    assert solve(original,moment_budget=0).label=="UNRESOLVED"
    assert decide(original,moment_budget=0).lower==Fraction(1,4)
    gates,t = guarded_mix()
    frozen = json.loads(Path(__file__).with_name("quadratic_sector_witness.json").read_text())
    assert (frozen["initial"],frozen["output"])==(0,t)
    assert [tuple(g) for g in frozen["gates"]]==gates
    exact = (1-Fraction(15,16)**7)/2
    assert mixed_reference(gates,14,t)==exact
    cert = decide(gates,t,moment_budget=0)
    assert (cert.lower,cert.upper,cert.label)==(0,Fraction(1,2),"NO") and exact<Fraction(1,3)
    for n in (4,6):
        gates,t = guarded_mix(n)
        assert reference(gates,t)[0]==(1-Fraction(15,16)**(n//2))/2
    print("60-wire handoff back to charge transport; the new range decides the 57-wire mixed example.")


def gate_checks():
    rng = Random(4113)
    for n in (3,4,5):
        for step in range(12):
            gates = random_circuit(n,12+step,rng)
            initial,output = rng.randrange(1<<n),rng.randrange(n)
            p = reference(gates,output,initial)[0]
            exact = solve(gates,output,initial,prefer_exact=True)
            bound = solve(gates,output,initial,moment_budget=0)
            assert exact.lower==p==exact.upper and bound.lower<=p<=bound.upper
            # Arbitrary coherent prefixes in the masking construction p -> p/4.
            extra = [('H',n),('H',n+1),('CCX',output,n,n+2),('CCX',n+2,n+1,n+3)]
            masked = solve(gates+extra,n+3,initial,moment_budget=0)
            assert masked.label=="NO" and reference(gates+extra,n+3,initial)[0]==p/4
    plus = [('H',i) for i in range(4)]
    pairs = [('CCX',0,1,4),('CCX',2,3,4)]
    assert at_cut(plus,pairs,4).pairs==2
    assert solve(plus+pairs,4,moment_budget=0).label=="GAP"
    print("36 independent statevector comparisons, 36 coherent masking controls and a rank-four gap.")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived",action="store_true",help="run the unchanged Round 75 comparison")
    if parser.parse_args().archived:
        from cancellation_geometry_v75 import decide as archived
        prep,tail,t = hidden_copy(10)
        print("encoded",archived(prep+tail,t),flush=True)
        g,t = guarded_mix()
        print("mixed",archived(g,t),flush=True)
    else:
        projector_checks()
        gate_checks()
        examples()
        method_checks()
