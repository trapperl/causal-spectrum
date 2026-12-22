"""Independent fiber, circuit and rank controls for multiple arbitrary pairs per guard."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from random import Random

from bqp_experiment_v5 import reference, toggle
from cancellation_geometry_v9 import value
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import layout,monomial_oracle
from cancellation_geometry_v61 import parity_marginal
from multiple_zero_guards import cover_mean, endpoint_mean, evaluate, prepare, recover, solve, switches
from zero_guard_chain import matching_cover
from zero_guard_chain_checks import direct_distribution


def phases(rows,rng):
    m = len(rows)
    n = 2*m+3
    bits = [1 << j for j in range(n)]
    rng.shuffle(bits)
    b,d = bits[:2]
    z,x = bits[2:m+3],bits[m+3:]
    f = {b|d} | {x[p]|z[p]|z[p+1] for p in range(m)}
    g = {b|d}
    for p,row in enumerate(rows):
        for i,j in row:
            pair = b|z[i]|z[j]
            toggle(g,pair)
            toggle(g,pair|x[p])
    return n,f,g,b


def direct_mean(rows,dist):
    total = 0
    for v,weights in dist:
        poly = set()
        for p,row in enumerate(rows):
            if not (v >> p) & 1:
                for i,j in row:
                    toggle(poly,(1 << i)|(1 << j))
        total += sum(w*(1-2*value(poly,u)) for u,w in enumerate(weights))
    return Fraction(total,1 << (2*(len(rows)+1)))


def rank(rows):
    pivots = {}
    for v in rows:
        while v:
            p = v.bit_length()
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return len(pivots)


def rank_checks():
    for t in (1,2,3):
        for matrix in product(range(1 << t),repeat=t):
            total = sum(1 << (t-rank([row ^ (z & (1 << i)) for i,row in enumerate(matrix)]))
                        for z in range(1 << t))
            assert Fraction(total,4**t)<=Fraction(3,4)**t
    print("random-diagonal kernel inequality checked on all 530 matrices of orders 1 to 3")


def physical_switch_checks():
    m = 8
    for edge in ((2,7),(3,7),(0,8),(4,5)):
        rows = [[] for _ in range(m)]
        rows[3] = [edge]
        event, = switches(rows,{edge:[3]},[edge])
        free = 1 << event.guard
        zero = 1 << (event.guard-1)
        ones = sum(1 << i for i in event.sites) ^ free ^ zero
        groups = defaultdict(list)
        for a in range(1 << (m+1)):
            groups[a & (a >> 1)].append(a)
        for a in range(1 << (m+1)):
            if a & zero or (a & ones)!=ones:
                continue
            v = a & (a >> 1)
            changed = a ^ free
            assert v ^ (changed & (changed >> 1)) == free
            for b in groups[v]:
                assert all(((a^b) & (1 << i))==0 for i in edge)
    print("switch isolation and pinned coordinates checked over four full nine-vertex fiber tests")


def main():
    rng = Random(21452)
    rank_checks()
    physical_switch_checks()
    for m in range(1,7):
        dist = direct_distribution(m)
        for trial in range(12):
            rows = prepare([[(rng.randrange(m+1),rng.randrange(m+1)) for _ in range(1+trial%3)]
                            for p in range(m)],3)
            edges = {(i,j) for row in rows for i,j in row if i!=j}
            _,cover,_ = matching_cover(edges)
            exact = direct_mean(rows,dist)
            got,err = cover_mean(rows,cover,3)
            assert not err and got==exact
            if m<=4:
                assert endpoint_mean(rows,{v for row in rows for pair in row for v in pair})==exact
            result = evaluate(rows,cap=3)
            assert result.lower<=(1-exact)/2<=result.upper
    print("72 full fiber-Walsh comparisons, including loops and duplicate guards")
    gates_count = 0
    for m in (2,3,4):
        rows = [[(0,m),(1,m)] for _ in range(m)]
        n,f,g,b = phases(rows,rng)
        try:
            recover(f,g,n,b,1)
        except Unsupported:
            pass
        else:
            raise AssertionError("one-pair parse accepted two cubic pairs on an interior guard")
        for off,flip in product((False,True),repeat=2):
            gates,o = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g^({b} if off else set()))),
                             [b.bit_length()-1],flip)
            cert = solve(gates,o)
            assert cert.lower==cert.upper==reference(gates,o)[0]
            gates_count += 1
    print(gates_count,"gate/statevector comparisons with relabeling and complements")
    # All three of the remote frequency labels are read even when their own path links are inactive.
    m = 128
    rows = [[(0,m),(0,m//2)] for _ in range(m)]
    n,f,g,b = phases(rows,rng)
    gates,o = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[b.bit_length()-1])
    cert = solve(gates,o)
    assert cert.label=="NO" and cert.lower==cert.upper<=Fraction(1,4)
    # With even m the sign test uses three parities: U_0, U_mid+U_m, and sum V.
    fpath = {3 << p | (1 << (m+1+p)) for p in range(m)}
    forms = [1,(1 << (m//2)) | (1 << m),((1 << m)-1) << (m+1)]
    assert cert.lower==parity_marginal(fpath,2*m+1,forms)[7]==Fraction(7,128)
    print("128-link three-endpoint gate circuit:",cert.method,"p =",cert.lower)
    # Two matched pairs per tile; other guards add both off-diagonal entries.
    tiles = 352
    rows = [[] for _ in range(20*tiles+1)]
    m = len(rows)
    for start in range(0,20*tiles,20):
        a,b = start+1,start+6
        c,d = start+11,start+16
        rows[start+4] = [(a,b),(0,m)]
        rows[start+14] = [(c,d),(0,m)]
        rows[start+8] = [(a,d),(b,c)]
    rows = prepare(rows,2)
    edges = defaultdict(list)
    for p,row in enumerate(rows):
        for i,j in row:
            edges[i,j].append(p)
    matching,_,_ = matching_cover(edges)
    packed = switches(rows,edges,matching)
    cert = evaluate(rows)
    assert "rank" in cert.method and cert.label=="GAP"
    print("cross-coupled rank control:",m,"links,",len(packed),"switches, interval",
          float(cert.lower),float(cert.upper))


if __name__=='__main__':
    main()
