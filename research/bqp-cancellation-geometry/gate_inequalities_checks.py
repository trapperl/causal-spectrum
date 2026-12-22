"""Replay with OPENBLAS_NUM_THREADS=1 python gate_inequalities_checks.py"""
from collections import Counter
from fractions import Fraction as Q
from random import Random
from bqp_experiment_v5 import reference,local_rotation
from gate_inequalities import compact,build,propose,check_rows,verify,decide
from gap_sign_checks import random_case
from parity_moment_checks import instance


def replay(g,o,cap,positive=True):
    settings=dict(cap=cap,positivity=positive)
    system=build(g,o,**settings)
    bounds=[]
    for bit in (0,1):
        proof=propose(system,bit)
        assert proof is not None
        upper=verify(g,o,bit,proof,**settings)
        bounds.append(upper)
    return 1-bounds[1],bounds[0]


def ambiguous(g,o,positive):
    """Certify ambiguity of this exact menu using two feasible scalar assignments.
    These numbers need not come from any physical state. Test use only.
    """
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    names,rows,out=build(g,o,cap=4,positivity=positive)
    parts=[]
    for want in (False,True):
        ri,ci,val,rhs=[],[],[],[]
        for row,b,eq in rows:
            if eq!=want:
                continue
            for j,c in row.items():
                ri.append(len(rhs))
                ci.append(j)
                val.append(float(c))
            rhs.append(float(b))
        parts.extend((coo_matrix((val,(ri,ci)),shape=(len(rhs),len(names))).tocsc(),rhs))
    for polarity in (1,-1):
        cost=[0]*len(names)
        cost[out]=-polarity
        r=linprog(cost,*parts,bounds=(None,None),method='highs')
        assert r.success
        v=[Q(float(a)).limit_denominator(1<<22) for a in r.x]
        assert polarity*v[out]>=Q(1,3)
        for row,b,eq in rows:
            z=sum(v[j]*c for j,c in row.items())
            assert z<=b and (not eq or z==b)


def panel():
    rng=Random(42997)
    total=Counter()
    for i in range(200):
        n=rng.randrange(3,8)
        o=rng.randrange(n)
        g=[]
        for _ in range(rng.randrange(8,30)):
            op=rng.choice(['H','H','X','CX','CCX','CCX'])
            g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        p=reference(g,o)[0]
        lo,hi=replay(g,o,4)
        assert 0<=lo<=p<=hi<=1
        if Q(1,3)<p<Q(2,3):
            total['outside_promise']+=1
            continue
        total['promised']+=1
        solved=hi<Q(2,3) or lo>Q(1,3)
        if solved:
            total['exact' if lo==hi else 'one_sided']+=1
            assert (p<=Q(1,3))==(hi<Q(2,3))
        else:
            total['abstained']+=1
            ambiguous(g,o,True)
        low2,high2=replay(g,o,4,False)
        assert low2<=p<=high2
        if solved and high2>=Q(2,3) and low2<=Q(1,3):
            total['needed_joint_rows']+=1
            ambiguous(g,o,False)
    print('200 prior seeded circuits, cap 4',dict(total))
    print('Exact ambiguity checked on all abstentions and on joint-row ablations')


def check_rows_against_states():
    # Independently verify each generated row on the actual small circuit trajectory.
    import numpy as np
    from gap_sign_checks import dense
    rng=Random(4521)
    checked=0
    for trial in range(30):
        g,o=random_case(rng,4,12)
        names,rows,out=build(g,o,cap=9,simplify=bool(trial%2))
        gs,oo=compact(g,o,bool(trial%2))
        states=[np.eye(16)[:,0]]
        for gate in gs:
            states.append(dense(gate,4)@states[-1])
        values=np.zeros(len(names))
        for (t,x,z),j in names.items():
            assert (x&z).bit_count()%2==0
            v=states[t]
            values[j]=sum(v[i]*v[i^x]*(-1)**(i&z).bit_count() for i in range(16))
        for row,b,eq in rows:
            d=sum(float(c)*values[j] for j,c in row.items())-b
            assert d<1e-10 and (not eq or abs(d)<1e-10)
            checked+=1
        assert abs(values[out]-(1-2*float(reference(g,o)[0])))<1e-10
    print(checked,'row checks across 30 small trajectories')


def controls():
    assert max(len(local_rotation('CCX',x,z,3)[1]) for x in range(8)
               for z in range(8))==4
    assert decide([],0)[:2]==(0,0)
    assert decide([('X',10**8)],10**8)[:2]==(1,0)
    names,rows,out=build([],0)
    try:
        check_rows((names,rows,out),0,{1:Q(-1)})
        raise AssertionError('illegal negative multiplier accepted')
    except ValueError:
        pass
    assert verify([],0,0,{})==1
    assert verify([],0,0,{0:Q(-9,10)})==Q(1,10)
    print('Checked CCX expansion, empty and sparse labels, invalid sign and residual charge')
    for f in range(2):
        g,o=instance([('H',0),('H',1),('CCX',0,1,2)],2,rate=2,flip=f,layers=2)
        bit,u,proof=decide(g,o,cap=4)
        assert bit==f and u==Q(5,8)
        assert u==verify(g,o,bit,proof,cap=4)
        assert reference(g,o)[0]==(Q(7,8) if f else Q(1,8))
        print('Parity replay',len(g),'gates, bit',bit,'upper on opposite event',u,
              'nonzero multipliers',len(proof))

if __name__=='__main__':
    controls()
    check_rows_against_states()
    panel()
