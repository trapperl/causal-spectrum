"""Gate controls and independent exact checks of the populated-disagreement fit."""
import argparse
from fractions import Fraction
from random import Random

from bqp_experiment_v5 import bitlist, reference
from cancellation_geometry_v9 import mul, value
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import span
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import walsh
from cancellation_geometry_v45 import layout, monomial_oracle
from cancellation_geometry_v47 import minimum_cuts
from cancellation_geometry_v59 import discover
from cancellation_geometry_v72_checks import timed
from quartic_readout import cells
from cancellation_geometry_v75 import decide as old_portfolio
from aligned_branch_checks import rewrite as expand_polynomial
from aligned_branch_decision import solve as hulls
from supported_quadratic import solve, solve_phases, fit_on_support, local_model


def family(m):
    # Each graph block carries a nonlinear exact Fourier support equation.
    b = 1
    def graph(start):
        a,x,y,u,v = [1 << (start+j) for j in range(5)]
        dot = {x|u,y|v}
        alternate = {x|v,y|u,y|v}
        return dot ^ mul({a},dot ^ alternate), a, alternate, x
    f1,a,p,_ = graph(1)
    f2,c,r,x = graph(6)
    pair = {3<<11}
    copies = {3<<(14+3*i) for i in range(m)}
    f = f1 ^ f2 ^ {7<<11} ^ {7<<(14+3*i) for i in range(m)} ^ {a|b}
    h = mul({a},copies ^ {0}) ^ p ^ pair ^ mul({x},r ^ {c})
    return 14+3*m, f, mul({b},h)


def gates(m, scramble, flip=False, expanded=False):
    n,f,g = family(m)
    rng = Random(27100+m)
    mix = [('CX',*rng.sample(range(n),2)) for _ in range(5*n)] if scramble else []
    dual = [(name,v,u) for name,u,v in mix]
    mask = 1
    for _,u,v in reversed(mix):
        if mask & 1<<v:
            mask ^= 1<<u
    if expanded:
        def forms(operations):
            rows = [1<<i for i in range(n)]
            for _,u,v in operations:
                rows[v] ^= rows[u]
            return rows
        f,g = expand_polynomial(f,forms(mix)), expand_polynomial(g,forms(dual))
        mix,dual = [],[]
    return layout(n,mix+monomial_oracle(n,sorted(f)),dual+monomial_oracle(n,sorted(g)),
                  [a.bit_length()-1 for a in bitlist(mask)],flip)


def expected(m):
    return (5-3*Fraction(3,4)**m)/16


def independent_walsh(f,g,n,s):
    first = walsh([1-2*value(f,x) for x in range(1<<n)])
    sign = sum(first[w]*first[w^s]*(1-2*(value(g,w)^value(g,w^s))) for w in range(1<<n))
    return (1-Fraction(sign,1<<(2*n)))/2


def checks():
    # Exhaustive readout cross-checks on small inputs, across accepts and refusals.
    rng = Random(5172)
    hits = declines = 0
    for n in (4,5,6):
        for _ in range(10):
            rest = [m for m in range(0,1<<n,2) if m.bit_count()<=3]
            f = {t for t in rest if rng.random()<0.25} ^ {3}
            g = {t|1 for t in rest if rng.random()<0.25}
            try:
                got = solve_phases(f,g,n,1)
            except Unsupported:
                declines += 1
                continue
            assert got.lower == got.upper == independent_walsh(f,g,n,1)
            hits += 1
    print('small Walsh comparisons',hits,'declines',declines)
    # With full support and disagreement everywhere, a cubic cannot fit.
    mask=7
    model=local_model({7},mask)
    try:
        fit_on_support({7},{0},[mask],[model])
    except Unsupported:
        pass
    else:
        raise AssertionError('accepted a cubic on a full three-bit cube')

    for m in (1,2,4,8):
        n,f,g = family(m)
        for hidden in (False,True):
            circuit,o = gates(m,hidden)
            ans = solve(circuit,o,max_width=5)
            assert ans.lower == ans.upper == expected(m) and ans.label=='NO'
            assert sorted(ans.widths) == [3]*(m+1)+[5,5]
            old = hulls(circuit,o)
            assert (old.lower,old.upper)==(0,1)
            if m==1 and not hidden:
                assert reference(circuit,o)[0]==ans.lower
            print('pairs',m,'data wires',n,'hidden',hidden,'gates',len(circuit),
                  'max width',max(ans.widths),'p',ans.lower,'old hull',old.label,flush=True)
        circuit,o = gates(m,False,True)
        assert solve(circuit,o,max_width=5).lower == 1-expected(m)

    # Forecast the archived exact route without running its exponential summations.
    for m in (2,4,8):
        n,f,g = family(m)
        h = derivative(g,1)
        cuts = minimum_cuts(h,n,2)
        dimensions = []
        for _, quadratic in cells(h,(1<<n)-1,cuts):
            for twist in span(cuts):
                chart = discover(f,quadratic.symmetric_difference(bitlist(twist)),n,1)
                if chart is not None:
                    dimensions.append(chart.d)
        assert max(dimensions) >= 2*m-6
        print('prior quartic plan',m,'selectors',len(cuts),'D',max(dimensions),
              'quadratic sums',sum(1<<d for d in dimensions))
    # A genuine block-width refusal.
    circuit,o = gates(2,True)
    try:
        solve(circuit,o,max_width=4)
    except Unsupported:
        pass
    else:
        raise AssertionError('width cap was ignored')


def comparison(expanded=False):
    # Fixed constructions, order varied. Timing checks are separate from the theorem.
    for m in ((1,2) if expanded else (1,2,4,8)):
        circuit,o = gates(m,True,expanded=expanded)
        methods = [('R75',old_portfolio),('support',gate_adapter)]
        for name,fn in (methods[::-1] if m in (2,8) else methods):
            row = timed(fn,circuit,o,0)
            assert row['label'] in ('NO','TIMEOUT','UNRESOLVED')
            assert row['lower'] <= expected(m) <= row['upper']
            print('four-second comparison',m,name,row,flush=True)


def gate_adapter(circuit,output,initial):
    assert initial == 0
    return solve(circuit,output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--comparison',action='store_true')
    parser.add_argument('--expanded',action='store_true')
    args=parser.parse_args()
    if args.comparison or args.expanded:
        comparison(expanded=args.expanded)
    else:
        checks()
