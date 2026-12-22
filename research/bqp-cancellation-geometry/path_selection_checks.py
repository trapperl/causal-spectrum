"""Run python path_selection_checks.py in the research directory."""
from collections import Counter
from fractions import Fraction as F
import gc
from itertools import product
from random import Random

from bqp_experiment_v5 import reference
from influence_space import Reader, compile_actions, dot
from influence_space_checks import masked_panel
from joint_turns_checks import boundary, hidden_turns, random_circuit
from path_selection import solve, mass, child, gradients, choose, coordinate
from projection_rounds import fit_path
from projection_rounds_checks import weighted_family


def validate(r, p):
    assert r['lower'] <= p <= r['upper']
    for i,h in enumerate(r['history']):
        assert h['lower'] <= p <= h['upper']
        if i:
            prev = r['history'][i-1]
            assert prev['objective']-h['objective'] >= prev['score']/(1+4*r['actions']) > 0
        if 'mass' in h:
            assert h['score'] <= h['mass'] <= (1+4*r['actions'])*h['objective']
    if abs(1-2*p) >= F(1,3):
        assert r['label'] in ('UNRESOLVED','NO' if p <= F(1,3) else 'YES')


def panel():
    c = Counter()
    for g,o in masked_panel():
        p = reference(g,o)[0]
        r = solve(g,o)
        validate(r,p)
        c['total'] += 1
        c['splits'] += r['splits']
        for h in r['history']:
            if 'choice' in h:
                c[h['choice'][0]] += 1
        if abs(1-2*p) >= F(1,3):
            c['promised'] += 1
            if r['label'] != 'UNRESOLVED':
                c['solved'] += 1
                c['rank1'] += r['rank'] == 1
                c['maxrank'] = max(r['rank'],c['maxrank'])
                c['nonpoint'] += r['upper'] > r['lower']
            else:
                c[r['reason']] += 1
        if c['total']%25 == 0:
            gc.collect()
    assert c['promised']==226
    print("Native panel",dict(c))


def pair():
    for on,p in [(False,F(110881,524288)),(True,F(50059024049604593,72057594037927936))]:
        g,o = hidden_turns(on)
        r = solve(g,o)
        validate(r,p)
        assert r['rank']==2+on and r['label']==('YES' if on else 'NO')
        print("22 tests",r['label'],"rank",r['rank'],"probes",r['probes'],"nodes",r['nodes'],
              "interval",float(r['lower']),float(r['upper']),
              "choices",[h['choice'] for h in r['history'][:-1]])
        gc.collect()
    r = solve(*weighted_family(12))
    assert r['rank']==1 and r['label']=='NO'
    print("Weighted family, 12 data bits, rank",r['rank'],"nodes",r['nodes'])


def exhaust():
    # Cross-check prefix scores with direct inner products, including virtual bits.
    rng = Random(4287)
    checked = multi = 0
    for _ in range(40):
        g,o = random_circuit(rng,4,5,False,3)
        mode,flip,nd,ns,ops,ids = compile_actions(g,o)
        reader = Reader(nd,ns,ops,100000,2000000)
        v = reader.initial
        images = [[reader.act(i,v)] for i in range(len(ops))]
        G = [[F(1)]]
        H = [[[reader.gram(v,x)]] for x, in images]
        fit = fit_path(G,[H[i] for i in ids])
        if not fit['objective']:
            continue
        rows = gradients(fit['path'],[v],images,ids)
        _,_,score,total = choose(reader,rows,G,H,images,{'splits':0},10000,False)
        scores = []
        m = len(ids)
        for bits in product(range(2),repeat=nd+ns):
            vec = coordinate(reader.d,bits)
            u = reader.gram(vec,v)
            coeff = [reader.gram(vec,images[i][0]) for i in ids]
            path = [a for a, in fit['path']]
            raw = []
            for i,z in enumerate(path[1:]):
                value = (u-coeff[i])*z+m*coeff[i]*(z-path[i])
                if i+1<m:
                    value += m*coeff[i+1]*(z-path[i+2])
                raw.append(value)
            direct = dot(raw,raw)/reader.gram(vec,vec)
            sub = rows
            for q,bit in enumerate(bits):
                sub = child(reader.d,sub,q,bit)
            assert mass(reader,sub,len(bits)) == direct
            scores.append(direct)
        assert sum(scores)==total and max(scores)==score
        multi += ns>0
        checked += 1
    print("Exhaustive coordinate maxima and all leaves, nonzero gradients / with selectors",checked,multi)
    assert multi > 0


def spread(n, dense):
    # Three private taps in one frame. Flag 0 is the tested data bit.
    if dense:
        assert n%2 == 0
        g = [('H',q) for q in range(n+1)]
        g += [('CCX',q,q+1,0) for q in range(1,n,2)]
    else:
        g = [('CX',0,q) for q in range(1,n+1)]+[('H',0)]
    for y in range(n+2,n+5):
        g += [('H',y),('CCX',0,y,n+1)]
    return g,n+1


def basis_cases():
    for n in (8,32,64,128):
        g,o = spread(n-1,False)
        r = solve(g,o,extensions=False)
        validate(r,F(1,4))
        assert r['lower']==r['upper']==F(1,4) and r['rank']==2
        assert r['splits']==n and r['history'][0]['choice']==('coordinate',(1,)*n)
        print('One active label, wires / splits / rank',n,r['splits'],r['rank'])
    for n in (8,32,64):
        g,o = spread(n,True)
        if n==8:
            assert reference(g,o)[0] == F(1,4)
        r = solve(g,o,extensions=False,rank_cap=2)
        validate(r,F(1,4))
        h = r['history'][0]
        assert h['score']*(1<<n)==h['mass']
        assert 1 < h['support_floor'] <= (1<<n)
        assert r['splits']==n+1 and r['label']=='UNRESOLVED'
        stop = solve(g,o,extensions=False,prefix_cap=1)
        assert stop['support_floor']==h['support_floor']
        hybrid = solve(g,o)
        validate(hybrid,F(1,4))
        assert hybrid['rank']==2 and hybrid['lower']==hybrid['upper']==F(1,4)
        print('Flat support, exponent / certified support floor / hybrid rank',
              n,h['support_floor'],hybrid['rank'])


def caps():
    g,o,_ = boundary()
    p = reference(g,o)[0]
    stop = solve(g,o,extensions=False,prefix_cap=1)
    assert stop['reason']=='prefix cap' and stop['rank']==1
    validate(stop,p)
    for opts in [dict(rank_cap=1),dict(node_cap=2),dict(work_cap=5)]:
        r = solve(g,o,**opts)
        assert r['label']=='UNRESOLVED'
        validate(r,p)
    assert solve([('H',0)])['reason']=='requires projection chain'
    assert solve([('X',0)])['label']=='YES' and solve([])['label']=='NO'
    print("Rank, node, work and prefix limits, unsupported circuits and constants checked")


if __name__ == '__main__':
    caps()
    basis_cases()
    exhaust()
    pair()
    panel()
