"""Reproduce both the recovered 324-gate witness and the equivalent unresolved encoding."""
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import cone, random_circuit, reference
from cancellation_geometry_v69 import Certificate
from coverage_reduction import lift
from prefix_interface import decide as previous
from quadratic_sector_checks import mixed_reference
from reachable_readout import Analysis, Cut


def eval_bit(poly, x):
    return sum((x & m) == m for m in poly) % 2


def chart_checks():
    rng = Random(471)
    for _ in range(100):
        supports = [tuple(i for i in range(4) if rng.randrange(2)) or (0,) for j in range(2)]
        cut = Cut(tuple(zip(((0,2),(1,3)), supports)))
        rows = [(a&1) | ((a&2)<<1) | ((b&1)<<1) | ((b&2)<<2) for a,b in product(*supports)]
        f = {m for m in range(16) if rng.randrange(2)}
        g = {m for m in range(16) if rng.randrange(2)}
        nf, ng = cut.reduce(f), cut.reduce(g)
        assert all(eval_bit(f,x) == eval_bit(nf,x) for x in rows)
        assert (nf == ng) == all(eval_bit(f,x)==eval_bit(g,x) for x in rows)
        assert max((m.bit_count() for m in nf), default=0) <= max((m.bit_count() for m in f), default=0)


def random_checks():
    rng = Random(92183)
    edge_count = 0
    for _ in range(180):
        n = rng.randrange(3,7)
        g = random_circuit(n,rng.randrange(4,26),rng)
        out, bits = rng.randrange(n),rng.randrange(1<<n)
        a = Analysis(g,out,bits,block_cap=rng.randrange(1,5),degree=rng.randrange(1,4))
        end = len(g)
        truth = reference(g,out,bits)[0]
        for j,q,flip in a.transitions(end,a.out):
            other = reference(a.gates[:j],q,a.bits)[0] if q is not None else 0
            assert (1-other if flip else other) == truth
            edge_count += 1
        cert = a.decide(fallback=None)
        assert cert.lower <= truth <= cert.upper
    a = Analysis([('H',12),('TOFFOLI',12,35,109)],109,1<<35)
    assert a.decide().lower <= Fraction(1,2) <= a.decide().upper
    assert Analysis([],91,1<<91).decide().lower == 1
    print('180 exact statevector comparisons;',edge_count,'individual rewrites verified.')


def rotated_tail(gates, t):
    """Conjugate the lifted tail by H on t at both ends; implement CZ/CCZ on other targets."""
    start = next(i for i,g in enumerate(gates) if t in g[1:])
    result = list(gates[:start]) + [('H',t)]
    for g in gates[start:]:
        if g[-1] != t:
            assert t not in g[1:]
            result.append(g)
        elif g[0] == 'CX':
            q = g[1]
            result.extend([('H',q),('CX',t,q),('H',q)])
        else:
            assert g[0] == 'CCX'
            _,c,d,_ = g
            result.extend([('H',d),('CCX',c,t,d),('H',d)])
    return result+[('H',t)]


def encoding_checks():
    tail = [('CX',0,3),('CCX',0,1,3),('CX',1,2),('CCX',1,2,3)]
    alt = rotated_tail(tail,3)
    for bits in range(16):
        state = {bits:1}
        for name,*qs in alt:
            new = {}
            target = 1 << qs[-1]
            controls = sum(1 << q for q in qs[:-1])
            for x,amp in state.items():
                if name == 'H':
                    updates = [(x & ~target,amp),(x | target,-amp if x & target else amp)]
                else:
                    updates = [(x ^ target if x & controls == controls else x,amp)]
                for y,value in updates:
                    new[y] = new.get(y,0)+value
            state = {y:v for y,v in new.items() if v}
        expected = bits
        for _,*qs in tail:
            if all(expected >> q & 1 for q in qs[:-1]):
                expected ^= 1 << qs[-1]
        h_count = sum(g[0]=='H' for g in alt)
        assert h_count % 2 == 0 and state == {expected:1 << (h_count//2)}


def nested_checks():
    for complement in (False,True):
        source = [('H',0),('H',1),('CCX',0,1,2)]
        if complement:
            source.append(('X',2))
        p = Fraction(3 if complement else 1,4)
        small,t = lift(source,2,cells=1,phase_links=True)
        assert reference(rotated_tail(small,t),t)[0] == reference(small,t)[0] == p
        link_end = len(small) - (2*1+4)
        # One ordinary cell plus one last cell gives a six-gate mask/copy/correction tail.
        last_a = t-4
        coupled = small[:link_end]+[('CCX',2,last_a+3,last_a)]+small[link_end:]
        assert reference(coupled,t)[0] == p
        gates,out = source,2
        for cells in (3,5,7):
            gates,out = lift(gates,out,cells=cells,phase_links=True)
        # Supply only a solver for the exact original cone, to check composition.
        calls = []
        def base(g,o,b):
            calls.append((len(g),o))
            if g == source and o == 2 and b == 0:
                return Certificate('base',p,p)
            return Certificate('unresolved',Fraction(0),Fraction(1))
        decided = Analysis(gates,out).decide(fallback=base)
        assert decided.lower == decided.upper == p
        assert decided.method.endswith('/ base')
        print('Three nested lifts;',len(gates),'gates;',decided.label,'via original base;',len(calls),'fallback calls.')


def archived():
    here = Path(__file__).parent
    source = json.loads((here/'quadratic_sector_witness.json').read_text())
    v = json.loads((here/'coverage_reduction_witness.json').read_text())
    g = [tuple(row) for row in v['gates']]
    t = v['output']
    oldg = [tuple(row) for row in source['gates']]
    p = mixed_reference(oldg,14,source['output'])
    assert p == Fraction(97576081,536870912)
    assert lift(oldg,source['output'],phase_links=True) == (g,t)
    a = Analysis(g,t)
    edges = list(a.transitions(len(g),a.out))
    assert (292,56,0) in edges and (310,56,0) in edges
    assert cone(g[:292],56) == oldg
    assert previous(g,t).label == 'UNRESOLVED'
    cert = a.decide()
    assert cert.label == 'NO' and cert.cut == 292 and (cert.lower,cert.upper)==(0,Fraction(1,2))
    print('Unchanged 324-gate witness:',cert,'independent exact probability',p)
    # The special support allows d-controlled X(a): it swaps local rows 10 and 11.
    # This gate can change a populated basis label and is controlled by the source.
    last_a = t-4
    coupled = g[:310]+[('CCX',56,last_a+3,last_a)]+g[310:]
    cert = Analysis(coupled,t).decide()
    assert cert.label == 'NO'
    print('Extra source-controlled permutation:',len(coupled),'gates;',cert.label)
    rotated = rotated_tail(g,t)
    a = Analysis(rotated,t)
    assert len(rotated)==340 and not list(a.transitions(len(rotated),a.out))
    assert a.decide().label == 'UNRESOLVED'
    print('Same unitary in the alternate 340-gate encoding: UNRESOLVED.')


if __name__ == '__main__':
    chart_checks()
    random_checks()
    encoding_checks()
    nested_checks()
    archived()
