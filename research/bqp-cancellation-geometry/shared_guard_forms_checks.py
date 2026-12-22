"""Independent checks for the shared-form extension. Run from the research directory."""
from fractions import Fraction
from itertools import combinations, product
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import value
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import layout, monomial_oracle
from cancellation_geometry_v61 import parity_marginal
from multiple_zero_guards_checks import phases, direct_mean
from shared_guard_forms import evaluate, path_cell, polar, solve, spectrum, split_rows
from zero_guard_chain_checks import direct_distribution


def spectral_checks():
    sites = (1, 4, 16)
    coeffs = [0, *sites, *(i|j for i,j in combinations(sites,2))]
    points = [sum(s for j,s in enumerate(sites) if z>>j & 1) for z in range(8)]
    for index in range(1 << len(coeffs)):
        poly = {t for j,t in enumerate(coeffs) if index >> j & 1}
        got = dict(spectrum(poly))
        for w in points:
            coeff = Fraction(sum((-1)**(value(poly,u)+(w&u).bit_count()) for u in points),8)
            assert got.get(w,0)==coeff
        assert len(got)==2**len(polar(poly,sum(sites)))
    pairs = [1<<i | 1<<j for i,j in combinations(range(4),2)]
    for t in range(64):
        poly = {x for j,x in enumerate(pairs) if t>>j & 1}
        # Direct physical-pair pin mask. 3/4 is a rational upper bound on 1/sqrt(2).
        upper = sum(Fraction(3**(2-s.bit_count()),16) *
                    Fraction(3,4)**len(polar(poly,(3 if s&1 else 0)|(12 if s&2 else 0)))
                    for s in range(4))
        assert upper<=Fraction(1023,1024)**len(polar(poly,15))
    print("128 full sign spectra and 64 physical-pinning rank controls")


def fiber_checks(rng):
    count = 0
    for m in (2,3,4):
        dist = direct_distribution(m)
        for _ in range(10):
            rows = [[(i,j) for i in range(m+1) for j in range(i,m+1) if rng.randrange(3)==0]
                    for p in range(m)]
            got = evaluate(rows,cap=1)
            assert got.lower==got.upper==(1-direct_mean(rows,dist))/2
            count += 1
    assert path_cell([1,1,0],0,0)==Fraction(3,4)
    assert path_cell([1,1,0],1,0)==Fraction(1,4)
    rows = [[(0,1),(1,2),(2,3)],[(2,3),(0,1)],[(0,0),(1,1),(2,2)]]
    split = split_rows(rows,1,1)
    assert split.codes==[1,1,0] and split.residual[1]==[(1,2)]
    try:
        split_rows(rows,1,0)
    except Unsupported:
        pass
    else:
        raise AssertionError("a zero budget accepted a dense row")
    # Every row is an independent perturbation of one unknown common form.
    m = 40
    common = {(2*i,2*i+1) for i in range(m//2)}
    rows = [sorted(common | {(3,j)}) for j in range(4,m+1)]
    rows += [[] for _ in range(m-len(rows))]
    try:
        split_rows(rows,1,6)
    except Unsupported:
        pass
    else:
        raise AssertionError("strict dictionary unexpectedly fit six generators")
    noisy = split_rows(rows,1,1,noisy=True)
    assert len(noisy.forms)==1 and max(map(len,noisy.residual))==2
    for m in (3,4,5):
        pairs = list(combinations(range(m+1),2))
        for trial in range(6):
            templates = [set(rng.sample(pairs,len(pairs)//2)) for _ in range(2)]
            rows = []
            for p in range(m):
                selected = set()
                for form in templates:
                    if rng.randrange(2):
                        selected ^= form
                selected ^= {rng.choice(pairs)}
                rows.append(sorted(selected))
            split = split_rows(rows,1,2,noisy=True)
            for raw,coeff,residual in zip(rows,split.codes,split.residual):
                assert split.polynomial(coeff) ^ {1<<i | 1<<j for i,j in residual} == {1<<i | 1<<j for i,j in raw}
                assert len(residual)<=3
            result = evaluate(rows,cap=1,hidden_forms=2,log_factor=0)
            assert result.lower==result.upper==(1-direct_mean(rows,direct_distribution(m)))/2
    print("18 hidden-template fiber comparisons and 37 independent perturbed rows from one template")
    print(count,"independent full fiber-Walsh comparisons, correlated label and dictionary checks")


def gate_check(rows,rng,offset=False,flip=False,**options):
    n,f,g,b = phases(rows,rng)
    gates,o = layout(n,monomial_oracle(n,sorted(f)),
                     monomial_oracle(n,sorted(g^({b} if offset else set()))),
                     [b.bit_length()-1],flip)
    return solve(gates,o,cap=1,**options),gates,o


def main():
    rng = Random(4139)
    spectral_checks()
    fiber_checks(rng)
    rows = [[(0,1),(1,2),(0,3)],[(0,1),(1,2)],[(0,3),(1,1)]]
    for offset,flip in product((False,True),repeat=2):
        cert,gates,o = gate_check(rows,rng,offset,flip,hidden_forms=2,log_factor=0)
        assert cert.lower==cert.upper==reference(gates,o)[0]
    for k in (2,8,64):
        rows = [[] for _ in range(6*k+6)]
        rows[0] = rows[1] = [(6+6*i,9+6*i) for i in range(k)]
        cert,_,_ = gate_check(rows,rng)
        assert cert.lower==cert.upper==(1-Fraction(23,32)**k)/8
    print("4 gate/statevector comparisons and exact separated matching gate checks at k=2,8,64")

    # Each row is an expanding complete bipartite graph. The old three-parity
    # marginal gives an independent exact check on this many-guard instance.
    m = 32
    left,right = range(0,17,2),range(17,32,2)
    dense = [(i,j) for i in left for j in right]
    rows = [dense]*m
    got = evaluate(rows,cap=1)
    f = {3 << p | 1 << (m+1+p) for p in range(m)}
    forms = [sum(1<<i for i in left),sum(1<<i for i in right),((1<<m)-1)<<(m+1)]
    check = parity_marginal(f,2*m+1,forms)[7]
    assert got.lower==got.upper==check
    print(m,"guards with",len(dense),"pairs each, exact P =",check)

    # A fixed shared form couples the very endpoints used by the light switches.
    # Both labels must be charged in the combined error certificate.
    tiles = 500
    rows = [[] for _ in range(20*tiles+4)]
    background = []
    for start in range(0,20*tiles,20):
        a,b,c,d = (start+i for i in (1,6,11,16))
        rows[start+4] = [(a,b),(0,len(rows))]
        rows[start+14] = [(c,d),(0,len(rows))]
        rows[start+8] = [(a,d),(b,c)]
        background.append((a,c))
    rows[-2] = rows[-1] = background
    got = evaluate(rows,cap=2)
    assert got.method=="bounded residual switches" and got.label=="GAP"
    print("dense background with 500 light-switch tiles:",float(got.lower),float(got.upper))

    # A single scrambled path quadratic has full polar rank on 5000 vertices.
    n = 5000
    order = [j for i in range(n//2) for j in (i,i+n//2)]
    rows = [[] for _ in range(n-1)]
    rows[0] = rows[1] = list(zip(order,order[1:]))
    got = evaluate(rows,cap=1)
    bound = Fraction(1023,1024)**n
    assert got.method=="separated matching + static rank bound"
    assert (got.lower,got.upper)==(Fraction(1,8)-bound/2,Fraction(1,8)+bound/2)
    assert got.label=="NO"
    print("5000-vertex static-rank interval",float(got.lower),float(got.upper))


if __name__=="__main__":
    main()
