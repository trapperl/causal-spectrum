"""Reproduce the backward measurement checks in the BQP research directory."""
from collections import Counter
from fractions import Fraction
from random import Random
from pathlib import Path
import json
from backward_relations import evaluate, classical_relation, dependency_order
from bqp_experiment_v5 import reference
from readout_checks import encode
from collective_swap_reduction import collective_swap


def family(m, cubic=True, flip=False, locked=False):
    if m<1 or (locked and (not cubic or m<2)):
        raise ValueError('invalid group count or variant')
    o = 4*m
    g = []
    for j in range(m):
        a,b,c = 3*j,3*j+1,3*j+2
        g += [('H',a),('H',b),('CCX',a,b,c)]
        if j:
            g.append(('X',c) if cubic else ('CX',b,c))
    if locked:
        g += [('CX',3*j+k,0) for k in [0,1] for j in range(1,m)]
    for j in range(m):
        a,b,c = 3*j,3*j+1,3*j+2
        if cubic:
            g += [('CCX',a,b,3*m+j),('CCX',3*m+j,c,o)]
        else:
            g.append(('CCX',a,c,o))
    if flip:
        g.append(('X',o))
    return g,o


def random_checks():
    rng = Random(191024)
    for enc in [True, False]:
        counts = Counter()
        maxtemp = 0
        for _ in range(100 if enc else 400):
            n = 3 if enc else rng.randrange(3,8)
            g = []
            for _ in range(12 if enc else 40):
                op = rng.choice(['H','H','X','CX','CCX'] if enc else
                                ['H','H','CX','CCX','CCX','X'])
                g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
            o = rng.randrange(n)
            p = reference(g,o)[0]
            if enc:
                g,o = encode(g,n,o)
            q,s = evaluate(g,o,128 if enc else 64)
            if enc:
                assert q is not None
            if q is not None:
                assert q == p
            v,_,_ = classical_relation(g,o)
            assert v is None or v == p
            assert reference(dependency_order(g,o),o)[0] == p
            counts[s['peak_cut'] if q is not None else 'stop'] += 1
            maxtemp = max(maxtemp,s['peak_temp'])
        print('encoded' if enc else 'ordinary', counts, 'max temporary entries', maxtemp)


def family_checks():
    for f in (False, True):
        p = Fraction(1+2*f,4)
        base = [('H',0),('H',1),('CCX',0,1,2)] + [('X',2)]*f
        g,o = encode(base,3,2)
        q,s = evaluate(g,o,1)
        assert q == p and s['peak_cut'] == 1
        print('encoded example',len(g),q,s)
        for m in (1,2,3,4,8,16,32):
            g,o = family(m,False,f)
            q,s = evaluate(g,o,1)
            assert q == p
            if m<=4:
                assert reference(g,o)[0] == p
            g,o = family(m,True,f)
            if m<=4:
                assert reference(g,o)[0] == p
            if m<=3:
                q,t = evaluate(g,o,512)
                assert q == p and t['peak_cut'] == 8**m
            q,t = evaluate(dependency_order(g,o),o,8)
            assert q == p
            print('groups',m,'p',p,'quadratic peak',s['peak_cut'],'scheduled cubic peak',t['peak_cut'])
        for m in (2,3,4,8,16,32,128):
            g,o = family(m,True,f,True)
            p = Fraction(1+6*f,8)
            q,peak,split = classical_relation(g,o)
            assert q == p
            if m<=4:
                assert reference(g,o)[0] == q
            if m == 3:
                for h in (g,dependency_order(g,o)):
                    v,s = evaluate(h,o,64)
                    assert v is None and s['peak_cut'] == 512
            print('linked',m,q,'peak monomials',peak,'split',split)


def archive_checks():
    d = json.loads(Path(__file__).with_name('combined_lift_witness.json').read_text())
    out = d['linked_output']
    for f in (False,True):
        g,o = collective_swap(d['linked_gates']+[('X',out)]*f,out,3)
        p,s = evaluate(g,o,256)
        print('archive',len(g),p,s)
        assert p is None and s['peak_cut'] > 256


if __name__ == '__main__':
    random_checks()
    family_checks()
    archive_checks()
