"""Run python interval_refit_checks.py in the research directory."""
from collections import Counter
from fractions import Fraction as F
from random import Random
from bqp_experiment_v5 import reference
from influence_space import dot
from influence_space_checks import masked_panel
from interval_refit import solve, coarse_step, bounds
from joint_turns_checks import boundary,hidden_turns
from projection_rounds_checks import weighted_family


def verify(r,p):
    lo,hi = 0,1
    for h in r['history']:
        assert lo<=h['lower']<=p<=h['upper']<=hi
        lo,hi = h['lower'],h['upper']
    assert r['lower']<=p<=r['upper']
    if abs(1-2*p)>=F(1,3):
        assert r['label'] in ('UNRESOLVED','YES' if p>F(1,2) else 'NO')


def panel():
    c = Counter()
    stops = Counter()
    for g,o in masked_panel():
        p = reference(g,o)[0]
        r = solve(g,o)
        verify(r,p)
        c['total'] += 1
        c['refits'] += len(r['history'])
        if abs(1-2*p)>=F(1,3):
            c['promised'] += 1
            if r['label']!='UNRESOLVED':
                c['solved'] += 1
                c['rank '+str(r['rank'])] += 1
                c['with open diagonals'] += r['skipped']>0
        if r['reason'] not in ('promise','exact path'):
            stops[r['reason']] += 1
    print('Native panel',dict(c),'stops',dict(stops))
    assert c['solved']==c['promised']==226


def archived():
    for on,p in [(False,F(110881,524288)),(True,F(50059024049604593,72057594037927936))]:
        r = solve(*hidden_turns(on))
        verify(r,p)
        assert r['label']==('YES' if on else 'NO') and r['skipped']>0
        print('22 tests, default budgets',r['label'],'rank',r['rank'],'queries',r['queries'],
              'peak',r['peak'],'work',r['work'],'forced',r['forced'],'open',r['skipped'],
              'interval',float(r['lower']),float(r['upper']))
    # The first test rejects one of 4096 equally weighted labels. The second
    # rejects one of two independent labels. Leave the first entirely unknown.
    g,o = weighted_family(12)
    tap = next(i for i,t in enumerate(g) if t[0]=='CCX' and t[-1]==o)
    g = g[:2*tap]+[('H',100),('H',101),('CCX',101,100,o)]
    r = solve(g,o,width_cap=6)
    verify(r,(1-(1-F(1,4096))/2)/2)
    assert r['blocked']==1 and r['skipped']==1 and r['label']=='NO'
    assert r['refinements']==[(1,1)]
    print('One width failure, one other overlap resolved, upper probability',float(r['upper']))
    assert bounds([[1,0],[0,1]],[[F(1,2)]],[F(1,2)])==(F(1,2),F(1,2))
    assert bounds([[1,0],[0,1]],[[0]],[0])==(0,1)
    g,o,_ = boundary()
    for opt in [dict(work_cap=1),dict(width_cap=1),dict(rank_cap=1)]:
        r = solve(g,o,**opt)
        verify(r,reference(g,o)[0])
        assert r['label']=='UNRESOLVED'
    assert solve([('H',0)])['reason']=='requires projection chain'
    assert solve([('X',0)])['label']=='YES' and solve([])['label']=='NO'


def project(b,z):
    scale = dot(b,z)/dot(b,b)
    return [scale*a for a in b]


def diff(a,b):
    return [x-y for x,y in zip(a,b)]


def inspect(axes,path):
    m = len(axes)
    miss,drift,directions = [],[],[]
    for b,a,z in zip(axes,path,path[1:]):
        u = diff(z,project(b,z))
        v = project(b,diff(z,a))
        miss.append(dot(u,u))
        drift.append(dot(v,v))
        directions.append([x+m*y for x,y in zip(u,v)])
    return sum(miss)+m*sum(drift),miss,drift,directions


def approximate(axes,path,which):
    # Simulated interval provider. Only the checks know each true scalar.
    m = len(axes)
    def box(x,w):
        if which==0:
            return x,x+w
        if which==1:
            return max(F(0),x-w),x
        a = (x//w)*w
        return a,a+w
    j,M,D,dirs = inspect(axes,path)
    out = coarse_step([box(x,F(1,512*m)) for x in M],
                      [box(x,F(1,512*m**3)) for x in D])
    if out['kind']=='readout':
        mu = dot(path[0],path[-1])
        out = coarse_step([box(x,F(1,512*m)) for x in M],
                          [box(x,F(1,512*m**3)) for x in D],(mu-F(1,24),mu+F(1,24)))
        assert out['kind']=='decision'
        x = path[0]
        for b in axes:
            x = project(b,x)
        assert out['lower']<=(1-dot(x,path[0]))/2<=out['upper']
        return False
    assert out['kind']=='move'
    i = out['step']
    path[i] = diff(path[i],[out['eta']*y for y in dirs[i-1]])
    new = inspect(axes,path)[0]
    assert j-new>=out['drop']>=out['upper_cost']/(256*m**3)
    return True


def perturbations():
    rng = Random(41022)
    count = 0
    for m in (1,2,3,5,9,16):
        for _ in range(12):
            axes = [[1,rng.randint(-2,2),rng.randint(-2,2)] for i in range(m)]
            path = [[1,0,0]]+[[F(rng.randint(-8,8),8) for j in range(3)] for i in range(m)]
            for trial in range(3):
                count += approximate(axes,path[:],trial)
    print('Local moves checked at interval endpoints and on grids',count)
    for axes in [[[1,0],[1,0]],[[1,1],[0,1],[1,-1]],[[1,0],[1,1],[1,2]]]:
        path = [[1,0]]+[[0,0] for _ in axes]
        for k in range(4000):
            if not approximate(axes,path,2):
                break
        else:
            raise AssertionError('no readout')
        print('Repeated coarse updates, tests / moves before readout',len(axes),k)
    assert coarse_step([(0,1)],[(0,1)])['kind']=='refine'


if __name__=='__main__':
    perturbations()
    archived()
    panel()
