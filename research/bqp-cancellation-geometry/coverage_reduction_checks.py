"""Check the exact lift, the frozen failure routes and the support reduction."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
from random import Random

from bqp_experiment_v5 import BudgetExceeded, prefix_symmetries, random_circuit, reference
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v75 import prefix_mean
from coverage_reduction import lift, prepare_cell
from quadratic_sector import decide as frozen, quadratic_cuts, reduce_sector
from quadratic_sector_checks import mixed_reference
from shared_guard_forms import spectrum
from support_reduction import decide, simplify
from transported_charge import charge_bound, solve as join


def cell_checks():
    supports = ([0,1,2,4,5,6,10,15],[0,1,2,4,5,6,10,11])
    for last in (False,True):
        gates = prepare_cell(0,last=last)
        image = []
        for coin in range(8):
            x = coin
            for _,*qs in gates[3:]:
                controls = sum(1<<q for q in qs[:-1])
                if x&controls==controls:
                    x ^= 1<<qs[-1]
            image.append(x)
        assert sorted(image)==supports[last]
        activations = []
        for x in image:
            a,b,c,d = [(x>>i)&1 for i in range(4)]
            first = a & b
            second = (c^(first if last else 0)) & d
            assert first==second
            activations.append(first)
        assert sum(activations)==1
        for mask in range(1,16):
            assert {x^mask for x in image}!=set(image)
            assert len({(x&mask).bit_count()%2 for x in image})==2
        assert not prefix_symmetries(gates,0,0)[0][-1]
    print("Both eight-string supports verified; active first and second switches always agree.")


def small_checks():
    rng = Random(135109)
    for i in range(24):
        n = 3+i%2
        source = random_circuit(n,12+i,rng)
        output,initial = rng.randrange(n),rng.randrange(1<<n)
        expected = reference(source,output,initial)[0]
        for linked in (False,True):
            gates,t = lift(source,output,initial,cells=1,phase_links=linked)
            assert reference(gates,t)[0]==expected
        reduced = simplify(source,output,initial)
        p = reference(reduced.gates,reduced.output,reduced.initial)[0]
        assert reduced.interval(p,p)==(expected,expected)
    for i in range(16):
        g = random_circuit(5,15+i,rng)
        g += [('H',5),('H',6),('CCX',5,6,7),('CX',0,7)]
        r = simplify(g,7,cap=2)
        truth = reference(g,7)[0]
        p = reference(r.gates,r.output,r.initial)[0]
        assert r.interval(p,p)==(truth,truth)
    print("48 full statevector comparisons of the lift; 40 independent support-reduction comparisons.")


def all_routes(g,t):
    history,n,_ = prefix_symmetries(g,t,0)
    cuts = list(quadratic_cuts(g,t))
    assert [i for i,_ in cuts]==[len(g),len(g)-1]
    for cut,q in cuts:
        sector = reduce_sector(q,history[cut],n)
        assert sector.bounds()==(0,1)
        assert not sector.equations and sector.moment_count() in (1,4)
        for mask,_ in spectrum(sector.residual):
            assert mask & (1<<t)
            try:
                prefix_mean(g[:cut],mask,0)
            except BudgetExceeded:
                continue
            raise AssertionError("prefix parity unexpectedly completed")
    try:
        join(g,t,width=3)
    except Unsupported:
        pass
    else:
        raise AssertionError("transport unexpectedly completed")
    assert charge_bound(g,t,width=3).label=="UNRESOLVED"
    f = frozen(g,t)
    assert (f.lower,f.upper,f.label)==(0,1,"UNRESOLVED")


def promise_checks():
    base = [('H',0),('H',1),('CCX',0,1,2)]
    for suffix,label,p in (([],"NO",Fraction(1,4)),([('X',2)],"YES",Fraction(3,4))):
        for linked in (False,True):
            g,t = lift(base+suffix,2,phase_links=linked)
            all_routes(g,t)
            r = simplify(g,t)
            answer = decide(g,t)
            if linked:
                assert r.gates==g and r.scale==1 and answer.label=="UNRESOLVED"
            else:
                assert answer.lower==answer.upper==p and answer.label==label
    print("All frozen routes checked on both promises in both encodings.")


def example(archived=False):
    folder = Path(__file__).parent
    source = json.loads((folder/'quadratic_sector_witness.json').read_text())
    source_gates = [tuple(g) for g in source['gates']]
    p = mixed_reference(source_gates,14,source['output'])
    assert p==Fraction(97576081,536870912)
    for linked in (False,True):
        g,t = lift(source_gates,source['output'],phase_links=linked)
        all_routes(g,t)
        r = simplify(g,t)
        answer = decide(g,t)
        if linked:
            witness = json.loads((folder/'coverage_reduction_witness.json').read_text())
            assert (witness['initial'],witness['output'])==(0,t)
            assert [tuple(g) for g in witness['gates']]==g
            assert r.gates==g and answer.label=="UNRESOLVED"
        else:
            assert (r.gates,r.output,r.scale)==(source_gates,source['output'],1)
            assert answer.label=="NO"
        print("82-wire example:",len(g),"gates, p =",p,"frozen unresolved, support route",answer.label)
        if archived:
            from cancellation_geometry_v75 import decide as round75
            result = round75(g,t)
            print("Round 75:",result,flush=True)
            assert result.label=="UNRESOLVED"


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archived",action="store_true")
    args = parser.parse_args()
    cell_checks()
    small_checks()
    promise_checks()
    example(args.archived)
