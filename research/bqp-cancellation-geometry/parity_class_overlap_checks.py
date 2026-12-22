"""Exact dense cross-checks, counterexample replay, and two scalable parity families."""
from fractions import Fraction
from pathlib import Path
from random import Random
import json

from bqp_experiment_v5 import parity, random_circuit, reference
from coverage_reduction import lift
from joint_pauli_readout import Readout, pull, syndrome
from outcome_overlap import decide as previous, solve as single_strings
from parity_class_overlap import analyze, decide, projector_mass, solve, split_gate


def dense_state(gates,n,initial=0):
    v = [0]*(1 << n)
    v[initial] = 1
    for name,*qs in gates:
        bit = 1 << qs[-1]
        mask = sum(1 << q for q in qs[:-1])
        for i in range(len(v)):
            if i & bit or (i & mask) != mask:
                continue
            j = i ^ bit
            a,b = v[i],v[j]
            v[i],v[j] = (a+b,a-b) if name=='H' else (b,a)
    return v


def projection(words,vector):
    v = list(vector)
    for x,z,s in words:
        v = [a + v[i^x]*s*(-1)**parity((i^x)&z) for i,a in enumerate(v)]
    return [Fraction(a,1 << len(words)) for a in v]


def gate_checks():
    rng = Random(6472)
    axes = ((0,1,1),(0,2,1),(4,0,1))
    valid = mixed = stop = 0
    for _ in range(300):
        chosen = rng.sample(range(3),rng.randrange(1,4))
        words = tuple((0,1<<q,rng.choice((-1,1))) for q in chosen)
        for _ in range(15):
            name = rng.choice(('H','CX','X'))
            g = (name,*rng.sample(range(3),2 if name=='CX' else 1))
            words = pull(Readout(words,frozenset()),g,3).axes
        vector = [rng.randrange(-5,6) for _ in range(8)]
        norm = sum(a*a for a in vector)
        projected = projection(words,vector)
        full = sum(a*b for a,b in zip(vector,projected))/norm
        assert projector_mass(words,dict(enumerate(vector)),3,norm) == full
        children = split_gate(words,('CCX',0,1,2),3)
        if children is None:
            stop += 1
            continue
        valid += 1
        mixed += len(children)==2 and all(syndrome(w,words) for w in axes)
        perm = [i^4 if i&3==3 else i for i in range(8)]
        # Reconstruct all eight columns of both operators, including their signs.
        for j in range(8):
            ket = [int(i==j) for i in range(8)]
            moved = projection(words,[ket[i] for i in perm])
            parts = [projection(child,ket) for child in children]
            assert [moved[i] for i in perm] == [sum(col) for col in zip(*parts)]
    assert split_gate(((1,0,1),(2,0,1),(0,4,1)),('CCX',0,1,2),3) is None
    assert stop and mixed
    print(valid,'complete Toffoli projector identities;',mixed,'splits needing a product guard;',stop,'rank-three stops.')


def event_checks():
    rng = Random(7821)
    partial = 0
    for _ in range(240):
        n = rng.randrange(3,7)
        gates = random_circuit(n,rng.randrange(3,48),rng)
        checks = [(rng.randrange(1 << n),rng.randrange(2)) for _ in range(rng.randrange(1,5))]
        initial = rng.randrange(1 << n)
        v = dense_state(gates,n,initial)
        mass = sum(a*a for i,a in enumerate(v) if all(parity(i&m)==b for m,b in checks))
        truth = Fraction(mass,sum(a*a for a in v))
        r = analyze(gates,checks,initial,state_cap=rng.choice((1,2,4,8)),split_cap=rng.choice((0,1,4)))
        assert r.certificate.lower <= truth <= r.certificate.upper
        partial += r.complement is not None
        exact = analyze(gates,checks,initial,state_cap=64)
        assert exact.certificate.lower == exact.certificate.upper == truth
    assert partial
    assert solve([('X',10**8)],10**8).lower == 1
    assert analyze([('H',9),('CNOT',9,35)],[(1<<9 | 1<<35,0)],state_cap=1).certificate.lower == 1
    assert analyze([],[]).certificate.lower == 1
    assert analyze([],[(0,1)]).certificate.upper == 0
    print('240 multi-equation dense comparisons;',partial,'used bounds on unfinished branches.')


def diffuse(n):
    return ([('H',q) for q in range(n)] + [('CX',q,0) for q in range(1,n-1)]
            + [('CCX',0,n-1,n)])


def noisy_source(source,m):
    # Six AND controls, then an independent parity of m fair bits.
    g = list(source)
    g.extend(('H',q) for q in range(6,12))
    g.append(('CCX',6,7,12))
    g.extend(('CCX',q,q+4,q+5) for q in range(8,12))
    g.extend(('H',q) for q in range(17,17+m))
    g.extend(('CX',q,17) for q in range(18,17+m))
    g.append(('CCX',16,17,0))
    return g


def family_checks():
    # Joint mass of a class with 2**96 strings. Each independent pair has fair XOR.
    large = analyze([('H',q) for q in range(192)], [(3 << (2*j),j%2) for j in range(96)],
                    state_cap=1,split_cap=0)
    assert large.certificate.lower == large.certificate.upper == Fraction(1,1 << 96)
    old_diffuse = previous(diffuse(16),16)
    assert old_diffuse.lower == old_diffuse.upper == Fraction(1,4)
    for n in (3,16,64,128):
        g = diffuse(n)
        r = analyze(g,[(1<<n,1)],state_cap=1,split_cap=1)
        assert r.certificate.lower == r.certificate.upper == Fraction(1,4)
        assert (r.prefix_peak,r.event.splits,r.event.completed)==(1,1,2)
        assert solve(g+[('X',n)],n,state_cap=1,split_cap=1).lower == Fraction(3,4)
        if n >= 16:
            assert single_strings(g,n,cap=4).label=='UNRESOLVED'
            # The AND event and an independent parity equation on untouched data bits.
            joint = analyze(g,[(1<<n,1),(6,1)],state_cap=1,split_cap=1)
            assert joint.certificate.lower == joint.certificate.upper == Fraction(1,8)

    source = [tuple(g) for g in json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())['source_gates']]
    for flip in (False,True):
        base = source + ([('X',0)] if flip else [])
        truth = Fraction(43 if flip else 21,64)
        r = analyze(base,[(1,1)])
        assert r.certificate.lower == r.certificate.upper == truth
        assert (r.cut,r.prefix_peak,r.event.splits,r.event.completed)==(45,32,11,12)
        for linked in (False,True):
            gates,out = lift(base,phase_links=linked)
            c = decide(gates,out)
            assert c.lower == c.upper == truth
        for m in (2,12,48,128):
            g = noisy_source(base,m)
            p = (63*truth+Fraction(1,2))/64
            r = analyze(g,[(1,1)],split_cap=143)
            assert r.certificate.lower == r.certificate.upper == p
            assert (r.event.splits,r.event.completed,r.event.omitted)==(143,144,0)
            c = solve(g)
            assert c.label == ('YES' if flip else 'NO') and c.lower <= p <= c.upper
            if m==2:
                assert reference(g)[0] == p
            if m==12:
                old = previous(g)
                assert (old.label,old.lower,old.upper)==('UNRESOLVED',0,1)
            print('parity bits',m,'wires',17+m,'old source flipped',flip,'exact',p,'default interval',c.lower,c.upper,flush=True)
    print('Diffuse family through 129 wires; source and both historical transformations exact on both labels.')


if __name__ == '__main__':
    gate_checks()
    event_checks()
    family_checks()
