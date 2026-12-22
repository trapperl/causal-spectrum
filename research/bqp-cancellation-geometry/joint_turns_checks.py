"""Run python joint_turns_checks.py. Only these checks use direct state evolution."""
from collections import Counter
from random import Random
from fractions import Fraction as F
from bqp_experiment_v5 import reference
from projection_influence import extract
from projection_influence_checks import boundary, direct_sign
from joint_turns import joint, score_bounds


def verify_forms():
    # Coefficients of the two universal inequalities, in a,b,c,d,x,y,v order.
    n=7
    a,b,c,d,x,y,v=[[F(i==j) for j in range(n)] for i in range(n)]
    rev=[3,2,1,0,5,4,6]
    def sub(p,q):
        return [u-t for u,t in zip(p,q)]
    zero=[(a,sub(a,v)), (b,sub(b,v)), (x,sub(x,a)), (x,sub(v,b)), (b,sub(x,a))]
    for s,m,k,weights,margin in [(1,16,19,[20,10,38,19,-4],F(1,12)),
                                  (-1,49,230,[231,65,461,51,-193],F(1,128))]:
        terms=[(s*m,a,c), (F(k,3)-m*margin,v,v), (-s*k,x,y)]
        terms += [(weight,u,t) for weight,(u,t) in zip(weights,zero)]
        A=[[F() for j in range(n)] for i in range(n)]
        for coef,u,t in terms:
            for i in range(n):
                for j in range(n):
                    A[i][j]+=coef*(u[i]*t[j]+t[i]*u[j]+u[rev[i]]*t[rev[j]]+t[rev[i]]*u[rev[j]])/4
        pivots=[]
        for i in range(n):
            pivot=A[i][i]
            assert pivot>=0 and (pivot or i==n-1)
            pivots.append(str(pivot))
            for j in range(i+1,n):
                for h in range(i+1,n):
                    A[j][h]-=A[j][i]*A[i][h]/pivot
        print('Rational pivots',s,', '.join(pivots))


def random_circuit(rng,n,k,cliff,targets=2):
    out=n+k
    g=[]
    for j in range(k):
        for _ in range(rng.randint(1,7)):
            op=rng.choice(['H','H','X','CX']+([] if cliff else ['CCX','CCX']))
            g.append((op,*rng.sample(range(n),{'H':1,'X':1,'CX':2,'CCX':3}[op])))
        t=out+rng.randrange(targets)
        g += [('H',n+j),('CCX',n+j,rng.randrange(n),t)]
    g += [('CX',out+i,out) for i in range(1,targets)]+[('X',out)]*rng.randrange(2)
    return g,out


def check(g,o,p,force=False):
    ans=joint(g,o,force=force)
    assert ans['lower']<=p<=ans['upper'],(g,o,p,ans)
    if abs(1-2*p)>=F(1,3):
        assert ans['label'] in ('UNRESOLVED','YES' if p>F(1,2) else 'NO')
    if 'score' in ans:
        lo,hi=score_bounds(ans['score'])
        mu=(1-2*p)*(-1)**ans['flip']
        assert lo<=mu<=hi
    return ans


def panel():
    rng=Random(51277)
    stats=Counter()
    for cliff in (True,False):
        for i in range(350):
            g,o=random_circuit(rng,rng.randint(3,5),rng.randint(1,7),cliff)
            p=reference(g,o)[0]
            r=check(g,o,p)
            if abs(1-2*p)>=F(1,3):
                stats['promised']+=1
                stats['old']+=r['previous']!='UNRESOLVED'
                stats['new']+=r['label']!='UNRESOLVED'
                if r['previous']=='UNRESOLVED':
                    print('Earlier abstention',i,p,r['label'],r['mode'],'queries',r['queries'],
                          'peak',r['peak_terms'],'exact',r['lower']==r['upper'])
    print('Previous 700, promised / old / combined',stats['promised'],stats['old'],stats['new'])
    assert list(stats[k] for k in ('promised','old','new'))==[226,222,226]
    rng=Random(829315)
    got=Counter()
    for i in range(300):
        k=4 if i<150 else rng.randint(2,7)
        g,o=random_circuit(rng,rng.randint(3,5),k,False,rng.randint(1,4))
        p=reference(g,o)[0]
        ans=check(g,o,p,True)
        got['score']+='score' in ans
        got['energy']+=ans['mode']=='joint'
        if abs(1-2*p)>=F(1,3):
            got['promised']+=1
            got['decided']+=ans['label']!='UNRESOLVED'
    print('Additional 300, scores / energy / promised / decisions',
          *(got[k] for k in ('score','energy','promised','decided')))


def boundary_case():
    g,o,_=boundary()
    p=F(687,1024)
    assert reference(g,o)[0]==p
    fast=check(g,o,p)
    full=check(g,o,p,True)
    assert fast['score']==-F(17,256) and fast['queries']==2 and fast['label']=='YES'
    assert full['lower']==full['upper']==p
    assert joint(g,o,cap=8)['label']=='UNRESOLVED'
    print('Boundary, score',fast['score'],'label',fast['label'],'pair queries',fast['queries'],
          'peak terms',fast['peak_terms'])
    print('Full energy audit, interval',full['lower'],full['upper'],'queries',full['queries'])
    # Repeating each test with fresh masks gives four commuting blocks.
    for n in (2,16,64):
        many=[]
        u=14
        for gate in g:
            if gate[0]=='CCX' and gate[-1]==o:
                for _ in range(n):
                    many.extend([('H',u),('CCX',gate[1],u,o)])
                    u+=1
            elif gate[0]!='H' or gate[1]<9:
                many.append(gate)
        ans=check(many,o,p)
        assert ans['block_lengths']==(n,)*4 and ans['queries']==2
        print('Repeated tests',4*n,'blocks',ans['block_lengths'],'score',ans['score'])



def hidden_turns(on):
    """Two native circuits sharing every P_i v. Only the hidden turn differs."""
    first=[0,1,2]
    second=[3,4,5,6]
    u,w,flag,active,helper,minus,out=range(7,14)
    gates=[('X',minus),('H',minus)]
    def zero_mark(q,t):
        xs=[('X',i) for i in q]
        prep=[('CCX',q[0],q[1],u)]
        if len(q)==4:
            prep.append(('CCX',u,q[2],w))
        return xs+prep+[('CCX',u if len(q)==3 else w,q[-1],t)]+prep[::-1]+xs
    def mark(q,i):
        # Odd tests pass the complement of the uniform line. Even tests
        # pass the all-zero line. The special last test passes nonzero.
        h=[('H',j) for j in q] if i%2==1 else []
        return h+zero_mark(q,flag)+([('X',flag)] if i>=0 and i%2==0 else [])
    def frame(q,j):
        g=[]
        for i in range(1,j):
            m=mark(q,i)
            g+=m+[('CX',flag,minus)]+m[::-1]
        return g
    order=[1,2,3,4,-2]
    labels=[(first,i) for i in order]+[(second,i) for i in range(1,13)]+[(first,i) for i in order[::-1]]
    for idx,(q,j) in enumerate(labels):
        y=14+idx
        prefix=frame(q,j)+mark(q,j)
        if q==second:
            if on:
                prefix+=zero_mark(first,active)+[('X',active)]
            prefix.append(('CCX',active,flag,helper))
        gates+=prefix+[('H',y),('CCX',helper if q==second else flag,y,out)]+prefix[::-1]
    return gates,out


def images(g,o):
    """Test-only application of each isolated projection to the same input."""
    stream,_,_=extract(g,o)
    def act(state,op):
        name,*q=op
        t=1<<q[-1]
        if name=='TEST':
            return {k:v for k,v in state.items() if not k & t}
        if name=='H':
            new=Counter()
            for k,v in state.items():
                new[k & ~t]+=v
                new[k | t]+=-v if k&t else v
            return {k:v for k,v in new.items() if v}
        mask=sum(1<<j for j in q[:-1])
        return {k^t if k&mask==mask else k:v for k,v in state.items()}
    # The circuits undo the data frame after each tap. Start at the
    # common state after preparing the minus ancilla.
    assert stream[:2]==[('X',12),('H',12)]
    result=[]
    i=2
    while i<len(stream):
        j=i
        while stream[j][0]!='TEST':
            j+=1
        section=stream[i:j]
        assert stream[j+1:j+1+len(section)]==section[::-1]
        state={0:1,1<<12:-1}
        for g in section+[stream[j][:2]]+section[::-1]:
            state=act(state,g)
        norm=1 << sum(g[0]=='H' for g in section)
        result.append({k:F(t,norm) for k,t in state.items()})
        i=j+1+len(section)
    return result


def test_hidden():
    g,o=hidden_turns(False)
    h,_=hidden_turns(True)
    ref=images(g,o)
    assert len(ref)==22 and ref==images(h,o)
    def turn(m,k):
        r=1-F(1,1<<m)
        a,b=F(1),r
        for _ in range(2,k+1):
            a,b=b,2*r*b-r*a
        return b
    r=F(7,8)**4-turn(3,4)**2
    mu=turn(4,12)*r
    assert direct_sign(g,o)==r and direct_sign(h,o)==mu
    assert r>F(1,3) and mu<-F(1,3)
    print('Same 22 projected inputs, opposite answers. Signs',r,mu)


if __name__=='__main__':
    verify_forms()
    boundary_case()
    panel()
    test_hidden()
