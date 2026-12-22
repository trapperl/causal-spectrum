"""Run python collective_influence_checks.py in the research directory."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import prod
from random import Random

from bqp_experiment_v5 import reference
from gate_scores import Scalars
from influence_space import compile_actions
from influence_space_checks import masked_panel
from joint_turns_checks import boundary,hidden_turns,random_circuit
from collective_influence import solve,plan,from_statistic,rotation_means,from_mean
from joint_completion import bounds, Model, verify, solve as geometry


def panel():
    c = Counter()
    for g,o in masked_panel():
        p = reference(g,o)[0]
        r = solve(g,o)
        c['total'] += 1
        c[r['reason']] += 1
        if 'mean' not in r:
            r = solve(g,o,width_cap=18)
            if 'mean' in r:
                c['completed on retry'] += 1
        assert r['lower']<=p<=r['upper']
        if abs(1-2*p)>=F(1,3):
            if 'mean' in r and r['peak']<=14:
                c['certified at default'] += 1
            c['promised'] += 1
            if 'mean' in r:
                assert r['label']==('YES' if p>F(1,2) else 'NO')
                assert abs(r['mean'])>=F(1,11)
                c['certified'] += 1
    print("One aggregate, native panel including width-18 retries",dict(c))
    assert c['promised']==c['certified']==226


def direct():
    rng = Random(8497)
    count = 0
    for k in range(15):
        g,o = random_circuit(rng,3,3,False,2)
        _,_,_,_,ops,ids = compile_actions(g,o)
        reader = Scalars(ops)
        rates = [rng.choice([F(0),F(1,8),F(1,4)]) for _ in ids]
        value = F(0)
        for mask in product((0,1),repeat=len(ids)):
            weight = prod(p if b else 1-p for p,b in zip(rates,mask))
            sub = tuple(i for i,b in zip(ids,mask) if not b)
            value += weight*reader.read(0,sub[::-1],0)
            count += 1
        r = solve(g,o,rate=rates)
        assert value==r['mean']
        p = reference(g,o)[0]
        assert r['lower']<=p<=r['upper']
    print("Nonuniform skip rates, enumerated subchains for verification only",count)
    assert solve([('H',0)])['label']=='UNRESOLVED'
    assert solve([])['upper']==0 and solve([('X',0)])['lower']==1
    assert solve(*boundary()[:2],work_cap=1)['label']=='UNRESOLVED'
    for b,p in [(False,F(110881,524288)),(True,F(50059024049604593,72057594037927936))]:
        g,o = hidden_turns(b)
        r = solve(g,o,width_cap=16,work_cap=8000000)
        assert r['lower']<=p<=r['upper'] and r['label']==('YES' if b else 'NO')
        # Even a coarse aggregate enclosure of radius 1/12 determines the winner.
        mean = r['mean']
        assert from_mean(mean-F(1,12),mean+F(1,12),F(1,4))['label']==r['label']
        print('22 tests',r['label'],'mean',float(mean),'work',r['work'],'width',r['peak'])


def rotate(m,a,b):
    c,s,d = b*b-a*a,2*a*b,b*b+a*a
    x,y = 1,0
    for _ in range(m):
        x,y = x*c-y*s,x*s+y*c
    return F(x*c**m,d**(2*m))


def shorter():
    for m in (4,9,22,64,128,256,512,1024):
        data = plan(m)
        weights,error,norm = data
        l = len(weights)-1
        assert error+F(1,16)<F(1,3)
        for a in (1,3):
            values = rotation_means(m,l,a,2*m)
            estimate = sum(c*t for c,t in zip(weights,values))
            exact = rotate(m,a,2*m)
            assert abs(exact-estimate)<=error
            out = from_statistic(data,estimate-F(1,16),estimate+F(1,16))
            assert out['lower']<=(1-exact)/2<=out['upper']
            if abs(exact)>=F(1,3):
                assert out['label']==('YES' if exact<0 else 'NO')
        print("Rotating lines, tests / cutoff / radius / coefficient norm",m,l,
              round(float(error),7),round(float(norm),5))


def gram():
    word = 'abcd'
    # Four-test score from the earlier note. Only its aggregate interval is given.
    obs = [(F(-9,128),F(-8,128),[(F(1,2),'ac'),(F(1,2),'bd')])]
    answer = bounds(word,obs)
    assert answer['label']=='YES' and answer['lower']<=F(687,1024)<=answer['upper']
    model = Model(word,obs)
    for sign,u,w in answer['certificates']:
        assert w is not None and verify(model,sign,w,u)
    assert not verify(model,1,[0]*(len(model.eq)+len(model.ge)),F(0))
    print('Four tests, aggregate interval only',answer['label'],
          float(answer['lower']),float(answer['upper']))
    assert bounds(word)['label']=='UNRESOLVED'
    for n in (2,4,8):
        # The first three frames of the boundary circuit, undone after each test.
        g,o,_ = boundary()
        _,_,_,_,ops,_ = compile_actions(g,o)
        out = 30
        native = []
        for j in range(3*n):
            frame,test,_,_ = ops[j%3]
            native += list(frame)+[('H',40+j),('CCX',40+j,test[1],out)]+list(frame[::-1])
        ans = geometry(native,out)
        _,_,_,_,_,ids = compile_actions(native,out)
        assert ans['label']=='NO' and len(set(ids))==3
        sign,u,w = ans['certificate']
        assert verify(Model(ids),sign,w,u)
        print('No scalar queries, repeated three-test pattern',len(ids),
              'upper probability',float(ans['upper']))


if __name__=='__main__':
    gram()
    direct()
    panel()
    shorter()
