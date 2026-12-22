"""Exhaustive small cross-checks for complementary affine summation."""
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import layout, monomial_oracle
from complementary_chain import compile_phases, irreducible, small_bias_point, solve
from supported_quadratic_checks import independent_walsh
from visible_separator_checks import brute_minimum, column_space


def chain(m, distant=False):
    b, d = 1,2
    z = [1 << (i+2) for i in range(m+1)]
    x = [1 << (m+3+i) for i in range(m)]
    first = {b|d} | {z[i]|x[i]|z[i+1] for i in range(m)}
    offset = m//2 if distant else 0
    j = {z[i+1]|x[(i+offset)%m] for i in range(m)}
    second = {b|d} | {b|d|term for term in j}
    return 2*m+3, first, second


def fibonacci(index):
    a,b = 0,1
    for _ in range(index):
        a,b = b,a+b
    return a


def main():
    rng = Random(231921)
    accepted = refused = 0
    for trial in range(120):
        n = 2+trial%6
        shift = rng.randrange(1<<n)
        f = {m for m in range(1<<n) if m.bit_count()<=3 and rng.random()<.15}
        g = {m for m in range(1<<n) if m.bit_count()<=4 and rng.random()<.12}
        r = derivative(g,shift)
        possible = any(all((m & ~s).bit_count()<=1 for m in f)
                       and all((m & s).bit_count()<=1 for m in r) for s in range(1<<n))
        try:
            compiled = compile_phases(f,g,n,shift)
        except Unsupported:
            assert not possible
            refused += 1
            continue
        assert possible
        assert (1-compiled.exact())/2 == independent_walsh(f,g,n,shift)
        accepted += 1
    print("120 partition comparisons;", accepted, "exact Walsh matches;", refused, "correct refusals")
    for m in (1,2,4,6,8,12):
        for distant in (False,True):
            n,f,g = chain(m,distant)
            compiled = compile_phases(f,g,n,1)
            p = (1-compiled.exact())/2
            assert 0<=p<=Fraction(1,4)
            if not distant:
                assert p==(1-Fraction(fibonacci(m+3),1 << (m+1)))/4
            if m<=6:
                assert independent_walsh(f,g,n,1)==p
            if m<=2:
                for flip in (False,True):
                    gates,o = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[0],flip)
                    cert = solve(gates,o)
                    assert cert.lower == cert.upper == (1-p if flip else p) == reference(gates,o)[0]
                _,_,cols = column_space(derivative(g,1),n)
                assert brute_minimum(f,cols,1)>=m
            print("links",m,"distant matching",distant,"p",p)
    # Exercise the small-bias core independently of the high-degree enumeration.
    for width in (2,3,4):
        field = 1 << width
        modulus = irreducible(width)
        length = 5
        points = [small_bias_point(x,y,length,modulus) for x in range(field) for y in range(field)]
        for mask in range(1,1 << length):
            signed = sum((-1)**((p & mask).bit_count()%2) for p in points)
            assert abs(signed)<=len(points)*(length-1)//field
    print("93 small-field nonconstant character bounds")


if __name__ == "__main__":
    main()
