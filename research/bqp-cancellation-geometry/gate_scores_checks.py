"""Run python gate_scores_checks.py. Explicit vectors are used only in tests."""
from collections import Counter
from fractions import Fraction as F
from random import Random
from bqp_experiment_v5 import reference
from gate_scores import Scalars, exact_score, select, solve
from influence_space import Reader, compile_actions
from influence_space_checks import masked_panel
from joint_turns_checks import boundary, hidden_turns, random_circuit
from path_selection_checks import spread
from projection_rounds import fit_path


def verify(r,p):
    assert r['lower']<=p<=r['upper']
    if abs(1-2*p)>=F(1,3):
        assert r['label'] in ('UNRESOLVED','YES' if p>F(1,2) else 'NO')
    for k,h in enumerate(r['history']):
        assert h['lower']<=p<=h['upper']
        if 'score' in h:
            assert h['score']>=h['objective']/(16*r['actions']**2)>0
        if k:
            last = r['history'][k-1]
            assert h['objective']<=last['objective']-last['drop']


def panel():
    c = Counter()
    for g,o in masked_panel():
        p = reference(g,o)[0]
        r = solve(g,o)
        verify(r,p)
        c['total'] += 1
        c[r['reason']] += 1
        if abs(1-2*p)>=F(1,3):
            c['promised'] += 1
            if r['label']!='UNRESOLVED':
                c['solved'] += 1
                c['rank '+str(r['rank'])] += 1
        for h in r['history']:
            if 'weights' in h:
                c['selections'] += 1
                c['mixed'] += sum(bool(t) for t in h['weights'])>1
    print('Native panel, default budgets',dict(c))
    assert c['promised']==c['solved']==226


def check_network():
    # Expand small recipes independently into individual words, then use the
    # older diagram implementation on each word to verify scalar contractions.
    rng = Random(8321)
    count = guarded = 0
    for _ in range(12):
        g,o = random_circuit(rng,3,4,False,2)
        mode,_,nd,ns,ops,ids = compile_actions(g,o)
        assert mode=='masked'
        guarded += int(ns>0)
        reader = Reader(nd,ns,ops,100000,2000000)
        net = Scalars(ops,16,15000000)
        cols = [[(F(1),reader.initial)]]
        for c in [(F(1),),(F(-1,4),F(3,2)),(F(5,8),F(1,2),F(-1))]:
            op = rng.choice(ids)
            net.recipes.append((op,c))
            cols.append([(a*b,reader.act(op,v)) for a,col in zip(c,cols) for b,v in col])
        for left,right in [(0,0),(0,3),(3,2),(3,3)]:
            for word in [(),(rng.choice(ids),),(rng.choice(ids),rng.choice(ids))]:
                image = cols[right]
                for op in reversed(word):
                    image = [(c,reader.act(op,v)) for c,v in image]
                want = sum(a*b*reader.gram(u,v) for a,u in cols[left] for b,v in image)
                assert want==net.read(left,word,right)
                count += 1
    print("Recipe overlaps matched expanded diagrams",count,"cases with selectors",guarded)
    assert guarded


def challenge(gates,source):
    n = 1+max([source]+[q for g in gates for q in g[1:]])
    f,a,b,c,o,y = range(n,n+6)
    g = [('H',f),('H',y),('CCX',y,f,o),('H',f)]
    g += gates+[('H',a),('H',b),('H',f),('CCX',a,b,c),('CCX',c,source,f)]
    for fresh in (y+1,y+2):
        g += [('H',fresh),('CCX',fresh,f,o)]
    return g,o


def hard_score():
    def formula(r):
        return ((177*r-63)**2+72**2+54**2)/37636
    assert formula(F(5,6))-F(1,20)>F(7,20)>formula(F(2,3))+F(1,20)
    sources = [[],[('X',0)],[('H',0)],[('H',1),('H',2),('CCX',1,2,0)],
               [('H',1),('H',2),('CCX',1,2,0),('X',0)]]
    for src in sources:
        p = reference(src,0)[0]
        r = 1-p/2
        g,o = challenge(src,0)
        assert reference(g,o)[0]==(1-(1+r)/4)/2
        mode,_,_,_,ops,ids = compile_actions(g,o)
        assert mode=='masked' and ids==[0,1,1]
        reader = Scalars(ops)
        G = [[F(1)]]
        H = [[[reader.read(0,(j,),0)]] for j in range(2)]
        assert H==[[[F(1,2)]]]*2
        fit = fit_path(G,[H[i] for i in ids])
        pick = select(G,H,ids,fit)
        assert reader.queries==2
        score = exact_score(reader,G,H,ids,fit,1,[F(1)])
        assert score==formula(r)
        assert exact_score(reader,G,H,ids,fit,pick['op'],pick['weights'])>=pick['score']
    print('Three-test score identity at source probabilities 0, 1, 1/2, 1/4, 3/4')
    print('Source NO score at least',formula(F(5,6)),'source YES at most',formula(F(2,3)))


def special():
    g,o,_ = boundary()
    p = reference(g,o)[0]
    for opt in [dict(width_cap=1),dict(work_cap=1),dict(rank_cap=1)]:
        r = solve(g,o,**opt)
        verify(r,p)
        assert r['label']=='UNRESOLVED'
    assert solve([('H',0)])['reason']=='requires projection chain'
    assert solve([])['label']=='NO' and solve([('X',0)])['label']=='YES'
    for n in (64,256):
        r = solve(*spread(n,True),audit=True)
        verify(r,F(1,4))
        assert r['lower']==r['upper']==F(1,4)
        print('Flat support, exponent / rank / peak width / scalar queries',
              n,r['rank'],r['peak'],r['queries'])
    for on,p in [(False,F(110881,524288)),(True,F(50059024049604593,72057594037927936))]:
        r = solve(*hidden_turns(on),width_cap=16,work_cap=40000000)
        verify(r,p)
        assert r['rank']==2+on and r['label']==('YES' if on else 'NO')
        print('22 tests',r['label'],'rank',r['rank'],'queries',r['queries'],'peak',r['peak'],
              'work',r['work'],'interval',float(r['lower']),float(r['upper']))
    r = solve(*hidden_turns(True))
    assert r['reason']=='width cap' and r['rank']==1
    verify(r,F(50059024049604593,72057594037927936))
    print("Caps preserve the last interval. Default width stops the 22-test YES at rank one.")


def audit():
    rng = Random(8203)
    n = mixed = 0
    for _ in range(45):
        g,o = random_circuit(rng,3,4,False,2)
        r = solve(g,o,prefer_words=False,audit=True,early=False,rank_cap=4)
        verify(r,reference(g,o)[0])
        for h in r['history']:
            if 'actual' in h:
                n += 1
                mixed += sum(bool(x) for x in h['weights'])>1
                assert h['actual']>=h['score']
    print('Exact score audits',n,'including mixed inputs',mixed)
    assert mixed>0


if __name__=='__main__':
    hard_score()
    check_network()
    special()
    audit()
    panel()
