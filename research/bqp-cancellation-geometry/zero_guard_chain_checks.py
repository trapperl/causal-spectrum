"""Exact controls for the zero-guard cover transfer and cancellation bound."""
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import bitlist, reference, toggle
from cancellation_geometry_v9 import value
from cancellation_geometry_v44 import walsh
from cancellation_geometry_v45 import layout, monomial_oracle
from zero_guard_chain import evaluate, exact_cover_mean, exact_span_mean, graph_data, matching_cover, recover, solve, witnesses


def phases(dest, rng=None):
    m = len(dest)
    n = 2*m+3
    bits = [1 << i for i in range(n)]
    if rng is not None:
        rng.shuffle(bits)
    b,d = bits[:2]
    z,x = bits[2:m+3],bits[m+3:]
    f = {b|d} | {v|z[p]|z[p+1] for p,v in enumerate(x)}
    g = {b|d}
    for p,q in enumerate(dest):
        if q is not None:
            pair = z[p]|z[q]
            toggle(g,b|pair)
            toggle(g,b|pair|x[p])
    return n,f,g,b


def direct_distribution(m):
    # Condition on the complete private measurement; then transform the fiber indicator.
    N = 1 << (m+1)
    groups = {}
    for a in range(N):
        v = (a & (a >> 1))
        groups.setdefault(v,[0]*N)[a] = 1
    return [(v,[x*x for x in walsh(row)]) for v,row in groups.items()]


def direct_moment(dest, distribution):
    m = len(dest)
    total = 0
    for v,weights in distribution:
        qform = set()
        for p,q in enumerate(dest):
            if q is not None and not v & (1 << p):
                toggle(qform,(1 << p)|(1 << q))
        total += sum(w*(1-2*value(qform,u)) for u,w in enumerate(weights))
    return Fraction(total,1 << (2*(m+1)))


def check_witnesses(dest, selected):
    edges = graph_data(dest)
    used = set()
    endpoints = set()
    for pair,zero,ones in selected:
        assert zero not in ones and not used & ({zero}|ones)
        assert not any(tuple(sorted((v,w))) in edges for v in pair for w in endpoints)
        used.update({zero}|ones)
        endpoints.update(pair)
        for a in range(1 << (len(dest)+1)):
            if a & (1 << zero) or not all(a & (1 << i) for i in ones):
                continue
            v = a & (a >> 1)
            assert sum(not (v & (1 << i)) for i in edges[pair])%2 == 1
            assert a & (1 << (pair[0]+pair[1]-zero))
            for b in range(1 << (len(dest)+1)):
                if (b & (b >> 1))==v:
                    assert not (b & (1 << zero))
                    assert b & (1 << (pair[0]+pair[1]-zero))


def main():
    rng = Random(62544)
    count = 0
    for m in range(1,8):
        dist = direct_distribution(m)
        cases = product([None,*range(m+1)],repeat=m) if m<=3 else (
            [rng.choice([None,*range(m+1)]) for _ in range(m)] for _ in range(22))
        for dest in cases:
            edges = graph_data(dest)
            matching,cover,neighbors = matching_cover(edges)
            mean = exact_cover_mean(dest,cover)
            assert direct_moment(dest,dist)==mean
            if m<=3:
                width = max([1]+[max(p+1,q)-min(p,q) for p,q in enumerate(dest) if q is not None])
                assert exact_span_mean(dest,width)==mean
            chosen = witnesses(dest,edges,matching,neighbors)
            bound = Fraction(1)
            for _,_,ones in chosen:
                bound *= 1-Fraction(1,1 << (len(ones)+2))
            assert abs(mean)<=bound
            if m<=5:
                check_witnesses(dest,chosen)
            count += 1
    print("exact fiber-Walsh comparisons",count)
    # Gate parser, complements and a direct statevector at the normal entry point.
    for dest in ((None,0,0),(2,0,0),(0,), (2,0,1,3)):
        n,f,g,b = phases(dest,rng)
        found,off = recover(f,g,n,b)
        assert not off
        for offset in (False,True):
            for flip in (False,True):
                phase = g ^ ({b} if offset else set())
                gates,o = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(phase)),
                                 [b.bit_length()-1],flip)
                cert = solve(gates,o)
                assert cert.lower==cert.upper==reference(gates,o)[0]
    print("16 gate/statevector comparisons including relabeling and both complements")
    for m in (4,16,128):
        dest = [None]+[0]*(m-1)
        n,f,g,b = phases(dest,rng)
        gates,o = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[b.bit_length()-1])
        cert = solve(gates,o)
        assert cert.label=="NO" and cert.lower==cert.upper==Fraction(1,8)-Fraction(1,1 << (m+2))
        print("endpoint hub",m,"links",n,"data wires","p",cert.lower)
    # Deliberately separated witnesses. Couplings cross half the chain.
    m = 4096
    dest = [None]*m
    for p in range(2,m//2-2,4):
        dest[p] = p+m//2
    edges = graph_data(dest)
    matching,cover,neighbors = matching_cover(edges)
    chosen = witnesses(dest,edges,matching,neighbors)
    cert = evaluate(dest,error_bits=3)
    assert cert.label=="GAP" and cert.method.endswith("bound")
    print("distant matching",len(matching),"packed witnesses",len(chosen),
          "probability radius upper bound",float((cert.upper-cert.lower)/2))
    n,f,g,b = phases(dest)
    gates,o = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[b.bit_length()-1])
    assert solve(gates,o)==cert
    for m in (4,32):
        ans = evaluate([m]*m)
        assert ans.label=="NO" and ans.lower==ans.upper<=Fraction(1,4)
        print("right endpoint hub with shared cubic",m,"links, p",ans.lower)
    # Local 3-input exact fact; amplitudes on the zero fiber retain interference.
    assert walsh([1,1,1,0])==[3,1,1,-1]


if __name__ == "__main__":
    main()
