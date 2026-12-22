"""Check exact frame conversion, choice completeness, and scalable positive and negative cases."""
import json
from fractions import Fraction
from pathlib import Path
from random import Random

from bqp_experiment_v5 import cone, normalize, random_circuit, reference
from outcome_overlap import evolve
from switching_frames import analyze, convert, decide
from transported_charge import compact_gates


def packet_bank(m, width, flip=False):
    """Dense Hadamard banks alternate with fresh correlated three-wire transfers."""
    if m < 1 or width < 3:
        raise ValueError('at least one packet and three bank wires required')
    g = []
    for j in range(m):
        g.extend(('H',q) for q in range(width))
        g.extend(('CCX',q,(q+1)%width,(q+2)%width) for q in range(width))
        g.extend(('H',q) for q in range(width))
        a,b,t = range(width+3*j,width+3*j+3)
        g.extend([('H',a),('CX',a,b),('CCX',a,b,t),('CCX',b,t,a),('CX',t,b),('H',t)])
    a,b,out = range(width+3*m,width+3*m+3)
    g.extend([('H',a),('H',b),('CCX',a,b,out)])
    g.extend(('CX',q,out) for q in range(a))
    if flip:
        g.append(('X',out))
    return g,out


def and_copies(m,flip=False):
    g = []
    for j in range(m):
        a,b,t = range(3*j,3*j+3)
        g.extend([('H',a),('H',b),('CCX',a,b,t)])
    out = 2
    for j in range(1,m):
        nxt = 3*m+j-1
        g.append(('CCX',out,3*j+2,nxt))
        out = nxt
    if flip:
        g.append(('X',out))
    return g,out


def physical(state, gates):
    for name,*w in gates:
        state = evolve(state,(name,1<<w[-1],sum(1<<q for q in w[:-1])))
    return state


def conversion_checks():
    rng = Random(29143)
    for _ in range(180):
        n = rng.randrange(2,8)
        labels = rng.sample(range(1<<n),rng.randrange(1,min(12,1<<n)+1))
        state = {y:rng.choice((-3,-1,1,2)) for y in labels}
        cliff = [g for g in random_circuit(n if n>=3 else 3,rng.randrange(5,35),rng)
                 if g[0]!='CCX' and max(g[1:])<n]
        actual = physical(state,cliff)
        for cap in {max(1,len(actual)-1),len(actual)}:
            got = convert(state,cliff,n,cap)
            if cap<len(actual):
                assert got is None
            else:
                assert got.keys()==actual.keys()
                pivot = next(iter(actual))
                assert all(a*actual[pivot]==actual[y]*got[pivot] for y,a in got.items())
    # A dense intermediate in the naive change of basis cancels exactly.
    hs = [('H',i) for i in range(80)]
    assert convert({0:1},hs + list(reversed(hs)),80,1) == {0:1}
    assert convert({0:1},hs,80,32) is None
    print('180 signed conversions checked at their exact support thresholds.')


def completeness_checks():
    rng = Random(8733)
    chart_changes = stops = 0
    for _ in range(100):
        n = rng.randrange(3,6)
        g = random_circuit(n,rng.randrange(8,36),rng)
        output, bits, cap = rng.randrange(n),rng.randrange(1<<n),rng.choice((1,2,4,8))
        r = analyze(g,output,bits,cap=cap,split_cap=1)
        gates = cone(normalize(g,output,bits),output)
        sites = sorted({output,*(q for gate in gates for q in gate[1:])})
        gates = compact_gates(gates,sites)
        start = sum(((bits>>q)&1)<<i for i,q in enumerate(sites))
        state = {start:1}
        cliffs = []
        reached = 0
        for i,gate in enumerate(gates,1):
            state = physical(state,[gate])
            if gate[0]!='CCX':
                cliffs.append(gate)
            sizes = [len(physical(state,reversed(cliffs[a:]))) for a in range(len(cliffs)+1)]
            if min(sizes)>cap:
                break
            reached = i
        assert r.reached == reached
        p = reference(g,output,bits)[0]
        assert r.certificate.lower <= p <= r.certificate.upper
        if r.reached == r.gates:
            assert r.certificate.lower == r.certificate.upper
        chart_changes += bool(r.switches)
        stops += r.reached < r.gates
    assert stops
    assert decide([('X',10**7)],10**7).lower == 1
    assert decide([('H',3),('CNOT',3,6),('TOFFOLI',3,6,21)],21).lower == Fraction(1,2)
    print('100 exhaustive per-cut comparisons;',chart_changes,'runs switched;',stops,'hit a genuine forward stop.')


def family_checks():
    for m,width in ((1,3),(3,5),(8,8),(16,12)):
        for flipped in (False,True):
            g,out = packet_bank(m,width,flipped)
            r = analyze(g,out,cap=8)
            p = Fraction(3 if flipped else 1,4)
            assert r.reached == r.gates == len(g) and r.peak<=8
            assert r.certificate.lower == r.certificate.upper == p
            if m==1:
                assert reference(g,out)[0] == p
            print(m,'packets;',out+1,'wires;',len(g),'gates;',len(r.switches),'switches;',
                  r.attempts,'candidate conversions; peak',r.peak,'p =',p,flush=True)
    for m in (3,8):
        for flipped in (False,True):
            g,out = and_copies(m,flipped)
            r = analyze(g,out,cap=4,split_cap=8)
            assert r.reached < 3*m
            p = Fraction(1,4**m)
            if flipped:
                p = 1-p
            assert r.certificate.lower <= p <= r.certificate.upper
            if m==3:
                assert reference(g,out)[0] == p
    print('AND-copy family exceeds the forward chart cap on both promised labels.')


def archive_checks():
    from parity_class_overlap import solve as parity_only
    folder = Path(__file__).parent
    old = json.loads((folder/'combined_lift_witness.json').read_text())['source_gates']
    new = json.loads((folder/'switching_frames_witness.json').read_text())['gates']
    for flip in (False,True):
        g = [tuple(x) for x in old] + ([('X',0)] if flip else [])
        p = Fraction(43 if flip else 21,64)
        r = analyze(g,cap=16)
        assert (r.reached,r.peak,len(r.switches)) == (62,16,1)
        assert r.switches[0][0] == 42 and r.certificate.lower == r.certificate.upper == p
        previous = parity_only(g,state_cap=16)
        assert (previous.lower,previous.upper) == (0,1)
        g = [tuple(x) for x in new] + ([('X',0)] if flip else [])
        p = Fraction(17 if flip else 47,64)
        assert reference(g)[0] == p
        r = analyze(g)
        assert (r.reached,r.join_attempts) == (106,107)
        c = decide(g)
        bounds = (13,225) if flip else (31,243)
        assert (c.lower,c.upper) == tuple(Fraction(q,256) for q in bounds)
        assert c.label == 'UNRESOLVED' and c.lower <= p <= c.upper
        expanded = analyze(g,cap=64)
        assert expanded.certificate.lower == expanded.certificate.upper == p
    print('Archived answers recovered at cap 16; default misses verified on both labels at the new witness.')


if __name__=='__main__':
    conversion_checks()
    completeness_checks()
    family_checks()
    archive_checks()
