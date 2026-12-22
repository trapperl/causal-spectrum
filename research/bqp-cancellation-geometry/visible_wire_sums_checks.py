"""Verify the exposed-wire certificate and the regular periodic-grid obstruction."""
from fractions import Fraction
from itertools import product
from random import Random
import sys

from bqp_experiment_v5 import reference
from cancellation_geometry_v8 import subassignments
from cancellation_geometry_v9 import value
from cancellation_geometry_v16 import derivative, quadratic_gap
from combined_coverage_checks import first_layer, graph
from paired_disagreement_families import phase_return
from paired_disagreements import analyze as paired, compile_paths
from shared_value_messages import decide
from site_label_counts_checks import changed_graph
from visible_wire_sums import certificate, degree_cuts, local_tables, remaining_sum


def grid_phase(s):
    m = s*s
    triples = [(3*i,3*i+1,3*i+2) for i in range(m)]
    edges = [(i*s+j, i*s+(j+1)%s) for i in range(s) for j in range(s)]
    edges += [(i*s+j, ((i+1)%s)*s+j) for i in range(s) for j in range(s)]
    return triples + [(3*i+k,3*j+k) for i,j in edges for k in range(3)]


def one_bit_bias(terms, sites):
    """Two power-of-two-normalized phase layers. The target is site zero's first bit."""
    phase = {sum(1 << q for q in t) for t in terms}
    all_bits = (1 << (3*sites))-1
    shift = sum(1 << next(q for q in t if q != 0) for t in terms if len(t)==2 and 0 in t)
    bias = 0
    for u,v in product((0,1),repeat=2):
        t = shift | (u << 1) | (v << 2)
        bias += (-1)**(u*v)*quadratic_gap(derivative(phase,t) ^ {1}, all_bits)
    return Fraction(bias, 2 << (3*sites))


def grid_bias(s):
    return one_bit_bias(grid_phase(s), s*s)


def algebra_checks():
    rng = Random(67)
    for _ in range(100):
        n = rng.randrange(2,10)
        axes = (1 << n)-1
        phase = {rng.randrange(1 << n) for _ in range(24)}
        phase = {m for m in phase if m.bit_count() <= 3}
        visible = rng.randrange(1 << n)
        private = axes ^ visible
        tables = local_tables(phase,private,1 << n)
        residual = {m for m in phase if not m & private}
        wanted = sum(1-2*value(phase,x) for x in subassignments(axes))
        assert remaining_sum(visible,residual,tables,1 << n,False) == wanted
        envelope = sum(abs(sum(1-2*value(phase,x | y) for x in subassignments(private)))
                       for y in subassignments(visible))
        assert remaining_sum(visible,residual,tables,1 << n,True) == envelope
    for _ in range(30):
        n = rng.randrange(2,6)
        terms = [tuple(rng.sample(range(n),min(n,rng.choice((2,3))))) for _ in range(5)]
        gates,out = phase_return(n,terms,2,rng.choice((True,False)))
        p = reference(gates,out)[0]
        cert = certificate(compile_paths(gates,out),64)
        if cert is not None:
            assert cert.lower <= p <= cert.upper
    for sites in (1,2,3):
        terms = [(3*i,3*i+1,3*i+2) for i in range(sites)]
        terms += [(3*i+k,3*(i+1)+k) for i in range(sites-1) for k in range(3)]
        gates,_ = phase_return(3*sites,terms,2)
        data = gates[:-(6*sites-1)]  # remove X layer and fresh-target AND
        assert 1-2*reference(data,0)[0] == one_bit_bias(terms,sites)
    # A single large private quadratic block with a small exposed boundary.
    n = 50
    y = 1 << n
    phase = {3 << i for i in range(n-1)} | {y | 3}
    assert local_tables(phase,y-1,2) is not None


def family_checks():
    for r in (3,6,12):
        m,_ = graph(r)
        for flip in (False,True):
            gates,out = changed_graph(r,'linked triples',flip)
            paths = compile_paths(gates,out)
            assert any(v.bit_count() == 2*m for v in degree_cuts(paths))
            cert = certificate(paths,64)
            bound = Fraction(25,32)**m
            assert (cert.lower,cert.upper) == ((1-bound,1) if flip else (0,bound))
            actual = decide(gates,out)
            assert actual.label == ('YES' if flip else 'NO')
    for s in (3,6,8):
        g,z = phase_return(3*s*s,grid_phase(s),2)
        p = compile_paths(g,z)
        assert list(degree_cuts(p)) == [p.variables,0]
        assert certificate(p,(len(g)+1)**2) is None
        assert grid_bias(s) == 0
        phase,_,bits = first_layer(g,z,s*s)
        first = sum(bits)
        assert {t for t in phase if t & ~first == 0} == {
            sum(bits[q] for q in term) for term in grid_phase(s)}
    if '--portfolio' in sys.argv:
        for flip in (False,True):
            g,z = phase_return(108,grid_phase(6),2,flip)
            assert decide(g,z).label == ('YES' if flip else 'NO')
            extra = paired(g,z).certificate
            assert (extra.lower,extra.upper) == (0,1)
            print(f'{len(g)}-gate periodic grid: combined entry decided, paired pass unresolved', flush=True)
    print('Conditional sums, local envelopes, both linked-triple answers and periodic-grid cuts verified.')


if __name__ == '__main__':
    algebra_checks()
    family_checks()
