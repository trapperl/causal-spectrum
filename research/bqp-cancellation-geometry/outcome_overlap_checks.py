"""Reproduce signed overlaps, source recovery, and sparse and diffuse families."""
from fractions import Fraction
import json
from pathlib import Path
from random import Random

from bqp_experiment_v5 import cone, normalize, random_circuit, reference
from coverage_reduction import lift
from outcome_overlap import analyze, decide
from pauli_block_join_checks import cat_bank


def exhaustive_rows(gates, output, initial, sites):
    """Build all amplitudes by dense paired updates, independent of the sparse evaluator."""
    masks = {q: 1 << i for i, q in enumerate(sites)}
    amps = [0] * (1 << len(sites))
    amps[sum(v for q,v in masks.items() if (initial >> q) & 1)] = 1
    for name, *qs in cone(normalize(gates, output, initial), output):
        bit = masks[qs[-1]]
        controls = sum(masks[q] for q in qs[:-1])
        for x in range(len(amps)):
            if x & bit or x & controls != controls:
                continue
            y = x ^ bit
            a,b = amps[x], amps[y]
            amps[x], amps[y] = (a+b, a-b) if name == 'H' else (b,a)
    return amps


def check_random():
    rng = Random(61542)
    count = bounded = 0
    for _ in range(180):
        n = rng.randrange(3,8)
        g = random_circuit(n,rng.randrange(5,50),rng)
        output, initial = rng.randrange(n), rng.randrange(1 << n)
        r = analyze(g,output,initial,cap=rng.choice((1,2,4,8,16)))
        truth = reference(g,output,initial)[0]
        assert r.certificate.lower <= truth <= r.certificate.upper
        amps = exhaustive_rows(g,output,initial,r.sites)
        assert sum(a*a for a in amps) == r.norm
        for row in r.rows:
            assert row.positive-row.negative == amps[row.label]
            count += 1
        bounded += bool(r.attempted)
    assert count and bounded
    assert decide([],37,1 << 37).lower == 1
    assert analyze([('h',9),('CNOT',9,42),('TOFFOLI',9,42,77)],77).certificate.lower == Fraction(1,2)
    print('180 random interval checks;',count,'exact signed rows;',bounded,'runs exceeded the prefix cap.')


def witness_checks():
    data = json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())
    gates = [tuple(g) for g in data['source_gates']]
    r = analyze(gates)
    assert (r.cut,r.prefix_peak,r.attempted,len(r.rows),r.norm) == (45,32,32,32,1 << 23)
    rows = {row.label:(row.positive,row.negative) for row in r.rows}
    small = {8:(0,1024),4:(896,0),12:(768,128),22:(896,256),32:(128,768)}
    assert {z:rows[z] for z in small} == small
    assert Fraction(sum((a-b)**2 for a,b in small.values()),r.norm) == Fraction(47,128)
    for flip in (False,True):
        source = gates + ([('X',0)] if flip else [])
        truth = Fraction(43 if flip else 21,64)
        assert reference(source)[0] == truth
        expected = ((Fraction(313,512),Fraction(215,256)) if flip
                    else (Fraction(41,256),Fraction(199,512)))
        for gs,out in ((source,0),lift(source),lift(source,phase_links=True)):
            cert = decide(gs,out)
            assert (cert.lower,cert.upper) == expected and cert.lower <= truth <= cert.upper
        cat,out = lift(cat_bank(8,flip),phase_links=True)
        cert = decide(cat,out)
        assert cert.lower == cert.upper == Fraction(3 if flip else 1,4)
    print('Six-wire source and both lifts certified on both labels; linked correlated pair exact.')


def heavy_family(m):
    gates = [('H',0)]
    for j in range(m):
        x,y = 2+2*j,3+2*j
        gates.extend([('H',x),('CCX',0,x,y),('H',x)])
    gates.extend(('CCX',0,2+2*j,1) for j in range(m))
    return gates


def family_checks():
    for m in (1,2,4,12,64):
        for flip in (False,True):
            g = heavy_family(m) + ([('X',1)] if flip else [])
            report = analyze(g,1,cap=4)
            anchor = next(row for row in report.rows if row.label == (2 if flip else 0))
            assert Fraction((anchor.positive-anchor.negative)**2,report.norm) == Fraction(1,2)
            assert anchor.reverse_peak == 2 and report.prefix_peak == 4
            assert report.certificate.label == ('YES' if flip else 'NO')
            if m <= 4:
                assert reference(g,1)[0] == Fraction(3 if flip else 1,4)
    for n in (6,20,64):
        g = [('H',q) for q in range(n)]
        g.extend(('CX',q,0) for q in range(1,n-1))
        g.append(('CCX',0,n-1,n))
        report = analyze(g,n,cap=4)
        assert report.certificate.label == 'UNRESOLVED'
        covered = report.certificate.lower + (1-report.certificate.upper)
        assert covered <= Fraction(6,1 << n)
        if n <= 6:
            assert reference(g,n)[0] == Fraction(1,4)
    print('Four-entry cap certifies up to 130 wires; diffuse family exhausts the single-string bound.')


if __name__ == '__main__':
    check_random()
    witness_checks()
    family_checks()
