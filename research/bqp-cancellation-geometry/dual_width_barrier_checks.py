"""Check the two mathematical barriers and replay the unmodified public solver."""
from fractions import Fraction
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import cone, parity, random_circuit, reference
from dual_width_barrier import lift
from switching_frames import analyze, decide
from cancellation_geometry_v69 import Certificate
from reachable_readout import Analysis
from parity_class_overlap import decide as fallback


def graph_paulis():
    labels = {0,1,2,7}  # a and b are the low bits; t = ab.
    def counts(s,n):
        return [sum(sum((-1)**parity(z & y) for y in s if (y ^ x) in s) != 0
                    for z in range(1 << n)) for x in range(1 << n)]
    assert counts(labels,3) == [5,4,4,4,0,4,4,4]
    assert sum(counts({a | (b << 3) for a in labels for b in labels},6)) == 29**2
    print('Single- and two-triple Pauli supports: 29 and 841.')


def mixing_checks():
    for m in range(1,6):
        mask = (1 << m)-1
        image = set()
        for seed in range(1 << (2*m)):
            a,b = seed & mask,seed >> m
            initial_dot = parity(a & b)
            for i in range(m-1):
                a ^= ((a >> i) & 1) << (i+1)
                b ^= ((b >> (i+1)) & 1) << i
            assert parity(a & b) == initial_dot
            image.add((a,b))
        assert len(image) == 1 << (2*m)

    # Enumerate every linear subspace and translate for one and two pairs.
    for m in (1,2):
        labels = range(1 << (2*m))
        mask = (1 << m)-1
        def q(x):
            return parity((x & mask) & (x >> m))
        spans = {frozenset({0})}
        for x in labels:
            spans |= {s | {y ^ x for y in s} for s in spans}
        largest = 0
        for s in spans:
            for t in labels:
                if all(not (q(t)^q(t^x)^q(t^y)^q(t^x^y)) for x in s for y in s):
                    largest = max(largest,len(s))
        assert largest == 1 << m
    print('Bilinear parity preserved exhaustively through five pairs; largest affine domains checked through two.')


def identity_checks():
    rng = Random(9954)
    for i in range(28):
        n = rng.randrange(3,6)
        g = random_circuit(n,rng.randrange(3,25),rng)
        out,initial = rng.randrange(n),rng.randrange(1 << n)
        p = reference(g,out,initial)[0]
        for links in (False,True):
            h,o,prepared,measured = lift(g,out,initial,pairs=1+i%3,phase_links=links)
            assert cone(h,o) == h and prepared < measured < len(h)
            assert reference(h,o)[0] == p
    print('56 exact full-circuit probability comparisons including nonzero inputs.')


def bounded_run(g,o,prepared,m,k,b,p):
    r = analyze(g,o,cap=k,split_cap=b)
    # This inequality uses the all-Clifford Pauli-support bound, not just the menu bound.
    assert k*k*8**m < 29**m and 3*(b+1) <= 2**m
    share = Fraction(b+1,1 << m)
    assert r.reached < prepared and r.join_attempts == r.reached+1
    assert r.certificate.lower <= share*p
    assert r.certificate.upper >= 1-share*(1-p)
    assert r.certificate.label == 'UNRESOLVED'
    return r


def solver_checks():
    simple = [('H',1),('H',2),('CCX',1,2,0)]
    data = json.loads(Path(__file__).with_name('switching_frames_witness.json').read_text())
    old_source = [tuple(g) for g in data['gates']]
    for flip in (False,True):
        source = simple + ([('X',0)] if flip else [])
        p = Fraction(3 if flip else 1,4)
        for m,k,b in ((4,4,2),(7,32,32),(9,32,32),(10,100,100)):
            g,o,f,_ = lift(source,pairs=m)
            r = bounded_run(g,o,f,m,k,b,p)
            if m == 7:
                c = decide(g,o,cap=k,split_cap=b)
                assert c.lower == c.upper == p
                print('50/51-gate simple lift;',r.certificate.label,'direct; full solver exact',p,flush=True)
        ph,o,prepared,_ = lift(source,pairs=7,phase_links=True)
        phase_result = bounded_run(ph,o,prepared,7,32,32,p)
        print(len(ph),'gates with interfering links; direct interval',
              phase_result.certificate.lower,phase_result.certificate.upper,flush=True)
        source = old_source + ([('X',0)] if flip else [])
        p = Fraction(17 if flip else 47,64)
        assert reference(source)[0] == p
        g,o,f,_ = lift(source,pairs=7)
        r = bounded_run(g,o,f,7,32,32,p)
        prior = fallback(g,o)
        c = decide(g,o)
        assert (prior.lower,prior.upper)==(0,1)
        assert c.label == 'UNRESOLVED' and c.lower <= p <= c.upper
        assert (c.lower,c.upper)==(r.certificate.lower,r.certificate.upper)
        # A separate composition can use the source cut, even though the forward
        # frame plus stabilizer-leaf route cannot reach the other side of the gadget.
        recovery = Analysis(g,o)
        assert (len(source),o,0) in recovery.transitions(len(g),o)
        def small_prefix(prefix,wire,bits):
            if len({wire, *(q for gate in prefix for q in gate[1:])}) > 6:
                return Certificate('outside six-wire diagnostic',Fraction(0),Fraction(1))
            return analyze(prefix,wire,bits,cap=64).certificate
        staged = recovery.decide(fallback=small_prefix)
        assert staged.lower == staged.upper == p
        print(len(g),'gates, true',p,'full default interval',c.lower,c.upper,'staged exact',p,flush=True)


if __name__=='__main__':
    graph_paulis()
    mixing_checks()
    identity_checks()
    solver_checks()
