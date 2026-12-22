"""A bounded, exact-arithmetic search for a shared action space.

Use solve(gates, output). The probability interval is unconditional, a label
uses the parent promise. Budget exhaustion can leave UNRESOLVED.
"""
from fractions import Fraction as F
from functools import lru_cache
from bqp_experiment_v5 import BudgetExceeded, Diagram, normalize, cone
from projection_influence import extract
from math import isqrt


def dot(a,b):
    return sum((x*y for x,y in zip(a,b)),F())


def mv(A,v):
    return [dot(row,v) for row in A]


def inverse(A):
    n=len(A)
    mat=[list(row)+[F(i==j) for j in range(n)] for i,row in enumerate(A)]
    for i in range(n):
        pivot=mat[i][i]
        if pivot<=0:
            raise ArithmeticError('basis lost independence')
        mat[i]=[x/pivot for x in mat[i]]
        for j in range(n):
            if j!=i and mat[j][i]:
                fac=mat[j][i]
                mat[j]=[x-fac*y for x,y in zip(mat[j],mat[i])]
    return [r[n:] for r in mat]


def root(q,bits=64):
    if q<0:
        raise ArithmeticError('negative squared norm')
    a=q.numerator << (2*bits)
    k=isqrt(a//q.denominator)
    return F(k+(k*k*q.denominator<a),1<<bits)


def compile_actions(gates,output,masked=True):
    """Each action is frame, test, optional virtual selector and active bit.
    A signed test is a reflection. A zero test is an orthogonal projection.
    """
    read=extract(gates,output) if masked else None
    if read is not None:
        stream,flip,_=read
        tags=[g[2] for g in stream if g[0]=='TEST']
        data=sorted({q for g in stream for q in (g[1:2] if g[0]=='TEST' else g[1:])})
        pos={q:i for i,q in enumerate(data)}
        sides={t:len(pos)+i for i,t in enumerate(sorted(set(tags)-set(tags[:1])))}
        frames=[]
        tests=[]
        for g in stream:
            if g[0]=='TEST':
                tests.append((len(frames),('PASS',pos[g[1]]),sides.get(g[2]),0))
            else:
                frames.append((g[0],*(pos[q] for q in g[1:])))
        mode='masked'
    else:
        # U = C R_m ... R_1 with C the accumulated H, X and CX circuit.
        # R_i = C_i^T CCX_i C_i. Compute the signed overlap U^T Z U.
        gs=cone(gates,output)
        data=sorted({output}|{q for g in gs for q in g[1:]})
        pos={q:i for i,q in enumerate(data)}
        sides={}
        frames=[]
        tests=[]
        flip=0
        for op,*qs in gs:
            g=(op,*(pos[q] for q in qs))
            if op=='CCX':
                tests.append((len(frames),g,None,0))
            else:
                frames.append(g)
        tests.append((len(frames),('Z',pos[output]),None,0))
        mode='reflection'
    # Adjacent inverse gates cancel. Share all equal frame prefixes.
    stack=[]
    seen=0
    unique={}
    operators=[]
    ids=[]
    for end,test,side,bit in tests:
        for g in frames[seen:end]:
            if stack and stack[-1]==g:
                stack.pop()
            else:
                stack.append(g)
        seen=end
        # The conjugated test ignores frame gates outside its backward cone.
        live=set(test[1:])
        active=[]
        for g in reversed(stack):
            if live.intersection(g[1:]):
                active.append(g)
                live.update(g[1:])
        key=tuple(reversed(active)),test,side,bit
        if key not in unique:
            unique[key]=len(operators)
            operators.append(key)
        ids.append(unique[key])
    if mode=='reflection':
        ids=ids+ids[-2::-1]
    else:
        for i in ids[::-1]:
            f,test,side,_=operators[i]
            if side is not None:
                key=f,test,side,1
                if key not in unique:
                    unique[key]=len(operators)
                    operators.append(key)
                ids.append(unique[key])
    return mode,flip,len(data),len(sides),operators,ids


class Metered(Diagram):
    """Stop even within a recursive diagram operation."""
    def __init__(self,n,nodes,limit):
        self.limit=limit
        super().__init__(n,nodes)

    def tick(self):
        self.work+=1
        if self.work>self.limit:
            raise BudgetExceeded('work cap')

    def mk(self,*args):
        self.tick()
        return super().mk(*args)

    def norm(self,*args):
        self.tick()
        return super().norm(*args)


class Reader:
    """Integer weighted decision diagrams for word-vector Gram queries.
    A basis vector is an integer edge divided by 2**shift and the common
    normalization sqrt(2**sides) for the uniform virtual register.
    """
    def __init__(self,nd,ns,ops,max_nodes,max_work):
        if nd+ns>260:
            raise BudgetExceeded('wire cap')
        self.d=d=Metered(nd+ns,max_nodes,max_work)
        self.ops=ops
        self.sides=ns
        self.probes=0
        self.gates=0
        self.inner=lru_cache(maxsize=max_nodes)(self.inner)
        self.gate=lru_cache(maxsize=max_nodes)(self.gate)
        e=d.one
        for q in reversed(range(nd)):
            e=d.mk(q,e,d.zero)
        self.initial=e,0

    def tick(self):
        self.d.tick()

    def inner(self,i,j,start):
        d=self.d
        self.tick()
        if i==j:
            return d.norm(i,start)
        q=min(d.top((1,i)),d.top((1,j)))
        ans=0
        for (a,k),(b,l) in zip(d.split((1,i),q),d.split((1,j),q)):
            if a and b:
                ans+=a*b*self.inner(k,l,q+1)
        return ans << (q-start)

    def gram(self,x,y):
        (a,i),p=x
        (b,j),q=y
        return F(a*b*self.inner(i,j,0),1<<(p+q+self.sides))

    def gate(self,e,g):
        self.tick()
        d=self.d
        name,*qs=g
        t=qs[-1]
        a,b=d.restrict(e,t,0),d.restrict(e,t,1)
        if name=='H':
            return d.mux(t,d.add(a,b),d.add(a,d.scale(b,-1)))
        if name=='Z':
            return d.mux(t,a,d.scale(b,-1))
        if name=='PASS':
            return d.mux(t,a,d.zero)
        swapped=d.mux(t,b,a)
        if name=='X':
            return swapped
        delta=d.add(swapped,d.scale(e,-1))
        for c in qs[:-1]:
            delta=d.mux(c,d.zero,d.restrict(delta,c,1))
        return d.add(e,delta)

    def act(self,i,vec):
        self.probes+=1
        d=self.d
        frame,test,side,bit=self.ops[i]
        e,shift=vec
        self.gates+=2*len(frame)+1
        for g in frame:
            e=self.gate(e,g)
            shift+=g[0]=='H'
        if side is None:
            e=self.gate(e,test)
        else:
            parts=[d.restrict(e,side,b) for b in (0,1)]
            parts[bit]=self.gate(parts[bit],test)
            e=d.mux(side,*parts)
        for g in reversed(frame):
            e=self.gate(e,g)
        self.tick()
        w,j=e
        if not w:
            return d.zero,0
        cut=min(shift,(abs(w)&-abs(w)).bit_length()-1)
        return (w>>cut,j),shift-cut


def fit(inv,H):
    """Coordinate action for independent, possibly nonorthogonal columns."""
    A=[mv(inv,col) for col in zip(*H)]
    return list(map(list,zip(*A)))


def walk(ids,models,n):
    v=[F(1)]+[F(0)]*(n-1)
    loss=[]
    for i in ids:
        A,L=models[i]
        leak=dot(v,mv(L,v))
        loss.append((i,v,root(leak)))
        v=mv(A,v)
    return v,loss


def return_bound(left,right):
    """Every missing path needs an exit strictly before a return."""
    mass=bound=F(0)
    priorities=[]
    for j,(_,_,r) in enumerate(right):
        priorities.append(mass*r)
        bound+=mass*r
        mass+=left[j][2]
    after=F()
    for j in reversed(range(len(left))):
        priorities.append(left[j][2]*after)
        after+=right[j][2]
    candidates=right+left[::-1]
    return bound,max(zip(priorities,candidates),key=lambda t:t[0])[1]


def escape(models):
    """Return first word length leaving the basis, or None for closure.

    The rows are coordinates of reachable vectors in the current basis.
    Linear elimination keeps at most rank many across all layers.
    """
    n=len(models[0][0])
    rows={0:[F(1)]+[F(0)]*(n-1)}
    frontier=[rows[0]]
    level=0
    while frontier:
        level+=1
        new=[]
        for v in frontier:
            for A,L in models:
                if dot(v,mv(L,v)):
                    return level
                z=mv(A,v)
                for j in range(n):
                    if z[j]:
                        if j not in rows:
                            rows[j]=[x/z[j] for x in z]
                            new.append(rows[j])
                            break
                        z=[x-z[j]*y for x,y in zip(z,rows[j])]
        frontier=new
    return None


def depth_error(m,depth):
    """A bound on the sign error for projections only."""
    if depth is None or 2*depth>m:
        return F(0)
    return root(F(m))/depth


def disturbance(gram,Hs,ids):
    """Minimize ||v-w||^2 + sum_i ||(I-P_i)w||^2 on the trial space."""
    n=len(gram)
    M=[[(1+len(ids))*gram[j][k]-sum(Hs[i][j][k] for i in ids)
        for k in range(n)] for j in range(n)]
    return 1-dot(gram[0],mv(inverse(M),gram[0]))


def verdict(lo,hi):
    no,yes=lo<=F(1,3),hi>=F(2,3)
    return ('UNRESOLVED' if yes else 'NO') if no else ('YES' if yes else 'GAP')


def solve(circuit,output=0,*,rank_cap=8,node_cap=100000,work_cap=2000000,
          masked=True,exact=False,by_depth=False):
    """Bound the probability, with default caps on rank and diagram work.

    exact=True keeps searching past a promise decision, subject to caps.
    by_depth=True asks for the shortest escaping word before longer ones.
    masked=False forces general reflection mode, even if masks are present.
    """
    if any(type(t)!=int or t<1 for t in (rank_cap,node_cap,work_cap)):
        raise ValueError('positive caps required')
    spec=compile_actions(normalize(circuit,output,0),output,masked)
    mode,flip,nd,ns,ops,ids=spec
    result=dict(mode=mode,actions=len(ids),unique=len(ops),data=nd,sides=ns,
                lower=F(),upper=F(1),label='UNRESOLVED',history=[],rank=0)
    if not ids:
        result.update(lower=F(flip),upper=F(flip),label=verdict(flip,flip),reason='constant')
        return result
    reader=None
    try:
        reader=Reader(nd,ns,ops,node_cap,work_cap)
        basis=[reader.initial]
        words=[()]
        images=[[] for _ in ops]
        Hs=[[] for _ in ops]
        gram=[]
        for n in range(1,rank_cap+1):
            x=basis[-1]
            row=[reader.gram(x,y) for y in basis]
            for r,b in zip(gram,row):
                r.append(b)
            gram.append(row)
            inv=inverse(gram)
            models=[]
            for i in range(len(ops)):
                image=reader.act(i,x)
                images[i].append(image)
                h=[reader.gram(y,image) for y in basis]
                H=Hs[i]
                for r,b in zip(H,h):
                    r.append(b)
                H.append(h)
                A=fit(inv,H)
                target=H if mode=='masked' else gram
                L=[[target[j][k]-dot(H[j],col) for k,col in enumerate(zip(*A))]
                   for j in range(n)]
                models.append((A,L))
            final,left=walk(ids,models,n)
            _,rev=walk(ids[::-1],models,n)
            bound,(i,v,_)=return_bound(left,rev[::-1])
            pair_error=bound
            depth=escape(models)
            if mode=='masked':
                bound=min(bound,depth_error(len(ids),depth))
            elif depth is None or 2*depth>len(ids):
                bound=F(0)
            center=dot(gram[0],final)
            if flip:
                center=-center
            lo=max(result['lower'],(1-center-bound)/2)
            hi=min(result['upper'],(1-center+bound)/2)
            cost=disturbance(gram,Hs,ids) if mode=='masked' else None
            if cost is not None:
                if flip:
                    lo=max(lo,1-cost)
                else:
                    hi=min(hi,cost)
            if lo>hi:
                raise ArithmeticError('contradictory intervals')
            result.update(label=verdict(lo,hi),lower=lo,upper=hi,rank=n)
            result['history'].append(dict(word=words[-1],center=center,error=bound,
                                          pair_error=pair_error,escape=depth,disturbance=cost))
            if lo==hi or (not exact and result['label']!='UNRESOLVED'):
                result['reason']='exact' if lo==hi else 'promise'
                break
            if n==rank_cap:
                result['reason']='rank cap'
                break
            L=models[i][1]
            b=max(range(n),key=lambda j:v[j]**2*L[j][j])
            if v[b]**2*L[b][b]<=0:
                raise ArithmeticError('no independent direction')
            if by_depth:
                _,i,b=min((len(words[k])+1,j,k) for j,(_,loss) in enumerate(models)
                          for k in range(n) if loss[k][k]>0)
                if len(words[b])+1!=depth:
                    raise ArithmeticError('inconsistent depth')
            basis.append(images[i][b])
            words.append(words[b]+(i,))
    except RecursionError:
        result['reason']='recursion cap'
    except BudgetExceeded as exc:
        result['reason']=str(exc)
    if reader:
        result.update(nodes=len(reader.d.nodes),work=reader.d.work,probes=reader.probes,
                      gate_visits=reader.gates)
    return result
