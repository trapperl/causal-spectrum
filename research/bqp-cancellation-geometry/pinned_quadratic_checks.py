"""Verify pinned-coordinate cancellation, including shared and shifted cubics."""
from fractions import Fraction
from random import Random
from itertools import combinations

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v9 import mul, value
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import layout, monomial_oracle
from complementary_chain import partition
from pinned_quadratic import certify, compile_phases, graph_mean, solve, subsets
from supported_quadratic_checks import independent_walsh


def chain(m, kind):
    b,d = 1,2
    z = [1 << (i+2) for i in range(m+1)]
    x = [1 << (i+m+3) for i in range(m)]
    chain_terms = {z[i] | x[i] | z[i+1] for i in range(m)}
    first = chain_terms | {b|d}
    n = 2*m+3
    if kind == 'bare':
        j = chain_terms
    else:
        j = set(mul(set(z[::2]), {x[i]|z[i if i%2 else i+1] for i in range(m)}))
    if kind == 'full':
        extras = []
        for _ in range(4):
            extras.append(1 << n)
            first.add(7 << n)
            n += 3
        q = {z[i+1]|x[(i+m//2)%m] for i in range(m)}
        j ^= {extras[0]|t for t in q | set(extras[1:])}
    return n,first,{b|t for t in j | {d}},sum(x)|d


def bare_probability(m):
    a,b = Fraction(3,4), Fraction(1,4)
    for _ in range(m):
        a,b = 3*(a+b)/4, (a-b)/4
    return (1-a-b)/2


def overlap(first, r, n, shift):
    # Direct full-spectrum oracle for a general readout sign, even off derivative inputs.
    from cancellation_geometry_v44 import walsh
    amps = walsh([1-2*value(first,x) for x in range(1 << n)])
    return Fraction(sum(v*amps[w^shift]*(1-2*value(r,w)) for w,v in enumerate(amps)),1 << (2*n))


def random_checks():
    rng = Random(72046)
    hits = mixed = shifted = 0
    for trial in range(90):
        n = 3+trial%4
        private = 1 << (n-1)
        if n>4:
            private |= 1 << (n-2)
        S = ((1 << n)-1) ^ private
        first = {m for m in subsets(S) if m.bit_count()<=3 and rng.random()<.17}
        gs = {}
        for j in bitlist(private):
            i,k = rng.sample(list(bitlist(S)),2)
            gs[j] = i|k
            first.add(j|i|k)
        shift = rng.randrange(1<<n)
        r = {m for m in range(1<<n) if m.bit_count()<=3 and
             (m & S).bit_count()<=1 and rng.random()<.16}
        for j,guard in gs.items():
            i = guard & -guard
            k = rng.choice(list(bitlist(S ^ i)))
            pair = i|k
            r ^= {pair|j}
            if j & shift:
                r ^= {pair}
            mixed += not (guard & k)
        plan = certify(first,r,n,shift,private)
        got = plan.exact()
        assert got == overlap(first,r,n,shift)
        for a in subsets(S):
            assert plan.conditional(a) == plan.conditional(a,use_gauss=False)
        shifted += bool(private & shift)
        hits += 1
    # An unshifted guard cannot be assumed active on the shifted second fiber.
    try:
        certify({7},{7},3,4,4)
    except Unsupported:
        pass
    else:
        raise AssertionError("used the wrong fiber")
    print("random exact overlap comparisons",hits,"private shifts",shifted,
          "mixed endpoint choices",mixed,"shifted false guard rejected")


def graph_checks():
    vertices = [1 << j for j in range(5)]
    all_edges = [u|v for u,v in combinations(vertices,2)]
    for index in range(1,1 << len(all_edges)):
        edges = {e for j,e in enumerate(all_edges) if index & (1 << j)}
        got, err = graph_mean(edges,3)
        independent = sum((1-2*value(edges,w))*3**(5-w.bit_count()) for w in range(32))
        assert err==0 and got==Fraction(independent,4**5)
    print("all 1023 nonempty labelled five-vertex graphs matched direct biased sums")
    for length in (16,128):
        n,f,g,_ = chain(length,'bare')
        gs,out = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[0])
        cert = solve(gs,out)
        assert cert.method=="shared cubic graph" and cert.lower==cert.upper==bare_probability(length)
        print("exact gate decision, bare path of",length,"links:",cert.label)
    for left,right in ((2,2),(8,9)):
        n = 2+left+right+left*right
        f = {3}
        for i in range(left):
            for j in range(right):
                f.add((1 << (2+i)) | (1 << (2+left+j)) |
                      (1 << (2+left+right+i*right+j)))
        g = {1|t for t in (f - {3}) | {2}}
        gs,out = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[0])
        cert = solve(gs,out)
        p = (1-Fraction(1,2**left))*(1-Fraction(1,2**right))/4
        assert cert.lower==cert.upper==p and cert.label=="NO"
        if left==2:
            assert independent_walsh(f,g,n,1)==p
        print("complete bipartite graph",left,right,"data wires",n,"p",p)


def main():
    graph_checks()
    random_checks()
    for kind in ('bare','collective','full'):
        for m in ((2,4) if kind=='full' else (2,4,6,8)):
            n,f,g,private = chain(m,kind)
            r = derivative(g,1)
            assert partition(f,r,n) is None
            plan = compile_phases(f,g,n,1)
            # Small decorated examples can exhaust the whole boundary even when
            # a different valid private split is discovered by the gate reader.
            if kind=='full':
                chosen = private | sum(1 << (2*m+3+3*i) for i in range(4))
                direct = certify(f,r,n,1,chosen)
                # Integrate out four independent triple-frequency bits analytically.
                small,basef,baseg,_ = chain(m,'collective')
                q = {(1 << (3+i)) | (1 << (m+3+(i+m//2)%m)) for i in range(m)}
                j = derivative(baseg,1) ^ {2}
                base = (1-Fraction(3,4)**(m//2))/4
                other_bias = overlap(basef,j ^ q,small,0)
                p = 3*base/4 + (1-other_bias/8)/8
                assert p <= Fraction(21,64)
                gs,out = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[0])
                answer = solve(gs,out)
                assert answer.lower == answer.upper == p and answer.label == "NO"
                if m==2:
                    assert (1-direct.exact())/2 == p
                    assert independent_walsh(f,g,n,1) == p
            else:
                p = (1-plan.exact())/2
                expected = bare_probability(m) if kind=='bare' else (1-Fraction(3,4)**(m//2))/4
                assert p == expected
                if m<=6:
                    assert independent_walsh(f,g,n,1)==p
            if m==2 and kind!='full':
                for flip in (False,True):
                    gs,o = layout(n,monomial_oracle(n,sorted(f)),monomial_oracle(n,sorted(g)),[0],flip)
                    cert=solve(gs,o)
                    assert cert.lower==cert.upper==(1-p if flip else p)==reference(gs,o)[0]
            print(kind,"links",m,"data wires",n,"p",p,flush=True)


if __name__ == "__main__":
    main()
