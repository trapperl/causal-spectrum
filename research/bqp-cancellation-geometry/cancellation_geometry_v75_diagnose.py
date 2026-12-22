"""Check the two-check example, then categorize abstentions on the frozen panel."""
from fractions import Fraction
from itertools import product
import json
from pathlib import Path

from cancellation_geometry_v70_checks import integer_state
from cancellation_geometry_v73_checks import cases as old_cases
from cancellation_geometry_v75 import TERM_CAP, ONE, probe, step
from cancellation_geometry_v75_checks import cases


def explain(g,o):
    first = max(1,(len(g)+3)//4)
    last = 3*len(g)//4
    terms = {(0,1<<o):ONE}
    eligible = 0
    exceeded = None
    for i in range(len(g)-1,first-1,-1):
        terms = step(terms,g[i])
        if len(terms)>TERM_CAP:
            exceeded = i
            break
        if i<=last and set(terms) != {(0,1<<o)}:
            eligible += 1
    return dict(eligible_positions=eligible,cap_exceeded_at=exceeded,
                reason=('unresolved with candidates' if eligible else
                        'suffix term cap' if exceeded is not None else 'unchanged readout'))


def example(g, output, initial):
    cut = 73
    terms = {(0,1<<output):ONE}
    for gate in reversed(g[cut:]):
        terms = step(terms,gate)
    assert set(terms)=={(0,4),(0,6),(0,12),(0,14)}
    table = {}
    for u,v,w in product(range(2),repeat=3):
        b = (u<<1)|(v<<2)|(w<<3)
        sign = sum(a*(-1)**((b&z).bit_count()%2) for (_,z),a in terms.items())
        bit = (1-sign)/2
        assert bit == (v ^ (u & (1-w)))
        table[u|(v<<1)|(w<<2)] = int(bit)
    for mask in range(1,8):
        for syndrome in (0,1):
            assert {bit for b,bit in table.items() if (mask&b).bit_count()%2==syndrome}=={0,1}
    state,h = integer_state(g[:cut],output,initial)
    sector = sum(int(a)**2 for i,a in enumerate(state.flat) if i&6==4)
    assert Fraction(sector,1<<h)==Fraction(3,8)
    population = int((state != 0).sum())
    peak = Fraction(max(int(state.max())**2,int(state.min())**2),1<<h)
    members = sum(bool(a) for i,a in enumerate(state.flat) if i&6==4)
    assert population==4096 and peak==Fraction(1,4096) and members==1536
    return dict(cut=cut,output=output,mask_bits=[1,2,3],sign_terms={z:str(a) for (_,z),a in terms.items()},
                sector_strings=1<<18,sector_mass='3/8',populated=population,
                sector_populated=members,largest_string_mass=str(peak),all_local_single_parities_mixed=True)


def run():
    root = Path(__file__).parent
    rows = {r['key']:r for r in map(json.loads,(root/'cancellation_geometry_v75_confirmation.jsonl').read_text().splitlines())}
    for key,n,k,g,o,a in cases():
        r = rows[key]
        if r['actual']!='GAP' and r['parity']['label']!=r['actual']:
            print(json.dumps(dict(key=key,analysis='abstention',**explain(g,o))))
        if key=='cg75-direct-v1/20/local/3':
            print(json.dumps(dict(key=key,analysis='example',**example(g,o,a))))
    archive = {r['key'] for r in map(json.loads,(root/'cancellation_geometry_v73_controls.jsonl').read_text().splitlines())}
    for key,n,k,form,g,o,a in old_cases():
        if key in archive and form=='original':
            evidence = {}
            ans = probe(g,o,a,evidence=evidence)
            print(json.dumps(dict(key=key,analysis='archived',label=ans.label,evidence=evidence),default=str))


if __name__=='__main__':
    run()
