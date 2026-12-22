"""Rational bounds on a whole projection path from selected gate overlaps.
The solver uses no state vectors. The four-block score tries at most eight
orders. The longer-path bound averages over targets algebraically.
"""
from fractions import Fraction as F
from math import isqrt
from bqp_experiment_v5 import local_bits, global_bits, local_rotation
from projection_influence import extract, groups, decide as geometry


def add(d,k,v):
    a=d.get(k,0)+v
    if a:
        d[k]=a
    else:
        d.pop(k,None)


def step(terms,g):
    op,*qs=g
    mask=sum(1<<i for i in qs)
    nxt={}
    for (x,z),a in terms.items():
        if (x|z)&mask==0:
            add(nxt,(x,z),a)
            continue
        e,parts=local_rotation(op,local_bits(x,qs),local_bits(z,qs),len(qs))
        for u,v,c in parts:
            w=((x & ~mask)|global_bits(u,qs),(z & ~mask)|global_bits(v,qs))
            add(nxt,w,a*F(c,1<<e))
    return nxt


def project(terms,q):
    # Left multiplication by (I+Z_q)/2, with X before Z in Pauli words.
    b=1<<q
    nxt={}
    for (x,z),a in terms.items():
        add(nxt,(x,z),a/2)
        add(nxt,(x,z^b),-a/2 if x&b else a/2)
    return nxt


class Overlaps:
    def __init__(self,stream,cap):
        self.stream=stream
        self.cap=cap
        self.indices=[i for i,g in enumerate(stream) if g[0]=='TEST']
        self.targets=[stream[i][2] for i in self.indices]
        self.cache={}
        self.peak=0
        self.attempts=0
        self.fresh=[]
        seen=0
        for g in stream:
            qs=g[1:2] if g[0]=='TEST' else g[1:]
            mask=sum(1<<q for q in qs)
            self.fresh.append(mask & ~seen)
            seen |= mask

    def moment(self,i,j):
        return self.product((i,j))

    def product(self,indices):
        key=tuple(sorted(set(indices)))
        if key in self.cache:
            return self.cache[key]
        self.attempts+=1
        marked={self.indices[i] for i in key}
        b=max(marked)
        terms={(0,0):F(1)}
        for t in range(b,-1,-1):
            g=self.stream[t]
            if t in marked:
                terms=project(terms,g[1])
            elif g[0]!='TEST':
                terms=step(terms,g)
            fresh=self.fresh[t]
            if fresh:
                nxt={}
                for (x,z),c in terms.items():
                    if not x&fresh:
                        add(nxt,(x,z & ~fresh),c)
                terms=nxt
            self.peak=max(self.peak,len(terms))
            if len(terms)>self.cap:
                return None
            if not terms:
                break
        ans=terms.get((0,0),F())
        self.cache[key]=ans
        return ans


def sqrt_up(a,bits=64):
    if a<0:
        raise ArithmeticError('inconsistent quadratic residual')
    t=a.numerator << (2*bits)
    n=isqrt(t//a.denominator)
    return F(n+(n*n*a.denominator<t),1<<bits)


def energy(gram):
    """Gram is indexed by v, P_1 v, ..., P_m v. Bound <v,P_m ... P_1 v>."""
    m=len(gram)-1
    if not m:
        return F(1),F(1)
    n=m+1
    # The coefficient vector in the time index is a centered interval
    # indicator. The vector in data space is w_i, v-w_i or v.
    rows=[]
    for i in range(1,n):
        rows.append((i-1,i, {i:1}, F(0)))
        rows.append((i,n, {0:1,i:-1}, F(0)))
    rows.append((m,n,{0:1},None))
    A=[]
    rhs=[]
    for i,(a,b,p,limit) in enumerate(rows):
        line=[]
        for c,d,q,_ in rows[:i+1]:
            overlap=max(0,min(b,d)-max(a,c))-F((b-a)*(d-c),n)
            line.append(overlap*sum(s*t*gram[j][k] for j,s in p.items() for k,t in q.items()))
        A.append(line)
        rhs.append((limit or 0)-F(b-a,n)*sum(s*gram[0][j] for j,s in p.items()))
    # Orthogonalize the constraint normals and the final objective in order.
    remaining=F(m,n)
    for i in range(2*m):
        pivot=A[i][i]
        if not pivot:
            if rhs[i]:
                raise ArithmeticError('inconsistent constraint')
            continue
        if pivot<0:
            raise ArithmeticError('indefinite Gram')
        remaining-=rhs[i]**2/pivot
        for j in range(i+1,2*m+1):
            ratio=A[j][i]/pivot
            if ratio:
                rhs[j]-=ratio*rhs[i]
                for k in range(i+1,j+1):
                    A[j][k]-=ratio*A[k][i]
    center=-rhs[-1]
    radius=sqrt_up(remaining*A[-1][-1])
    return max(F(-1),center-radius),min(F(1),center+radius)


def lifted(read,idx,anchor):
    """Fold the two arms of the overlap into one chain, fixing one target.
    A guarded step uses P if the virtual bit matches the chosen side, else I.
    """
    targets=read.targets
    steps=[(i,0) for i in idx]+[(i,1) for i in reversed(idx) if targets[i]!=anchor]
    gram=[[F(1)]]
    for r,(i,s) in enumerate(steps):
        a=F(1) if targets[i]==anchor else F(1,2)
        qi=read.moment(i,i)
        if qi is None:
            return None
        row=[1-a*(1-qi)]
        for j,t in steps[:r]:
            b=F(1) if targets[j]==anchor else F(1,2)
            both=a*b if targets[i]!=targets[j] else (a if s==t else F(0))
            qj=read.moment(j,j)
            pair=read.moment(i,j) if both else F(0)
            if pair is None:
                return None
            row.append(1-a*(1-qi)-b*(1-qj)+both*(1-qi-qj+pair))
        for old,v in zip(gram,row):
            old.append(v)
        row.append(row[0])
        gram.append(row)
    return gram


def split_four(stream,read):
    """Each block must commute internally and use just one accumulator."""
    if len(read.indices)<4:
        return None
    if len(read.indices)==4:
        return [(i,) for i in range(4)]
    starts=set(groups(stream)[1])
    blocks=[]
    for i,t in enumerate(read.targets):
        if i in starts or read.targets[i-1]!=t:
            blocks.append([])
        blocks[-1].append(i)
    if len(blocks)>4:
        return None
    while len(blocks)<4:
        j=max(range(len(blocks)),key=lambda j:len(blocks[j]))
        blocks.insert(j+1,[blocks[j].pop()])
    return [tuple(b) for b in blocks]


def four_score(read,blocks):
    """Mean of alternating pair overlaps. At most six distinct block pairs."""
    targets=[read.targets[b[0]] for b in blocks]
    others=sorted(set(targets)-{targets[0]})
    total=F()
    for mask in range(1<<len(others)):
        right={t for i,t in enumerate(others) if mask>>i & 1}
        order=([j for j,t in enumerate(targets) if t not in right]+
               [j for j in reversed(range(4)) if targets[j] in right])
        for j in (0,1):
            pair=read.product(blocks[order[j]]+blocks[order[j+2]])
            if pair is None:
                return None
            total+=pair
    return total/(2<<len(others))


def score_bounds(t):
    """Certified interval for the uncomplemented sign, even outside promise."""
    return (-F(1,3)+F(49,230)*(t+F(1,128)), F(1,3)+F(16,19)*(t-F(1,12)))


def joint(circuit, output=0, *, cap=1024, max_tests=32, force=False):
    """Use the four-block theorem first, then the trajectory energy test.

    force=True also runs the latter on inputs already classified, for audits.
    """
    if type(cap)!=int or cap<1 or type(max_tests)!=int or max_tests<0:
        raise ValueError('positive term cap and nonnegative test budget required')
    gates=list(circuit)
    prior=geometry(gates,output)
    res=dict(prior,previous=prior['label'],queries=0,attempts=0,peak_terms=0,mode='geometry')
    if not prior['recognized'] or (not force and prior['label']!='UNRESOLVED'):
        return res
    stream,flip,_=extract(gates,output)
    read=Overlaps(stream,cap)
    idx=list(range(len(read.indices)))
    a,b=F(-1),F(1)
    blocks=split_four(stream,read)
    if blocks:
        t=four_score(read,blocks)
        if t is not None:
            a,b=score_bounds(t)
            res.update(mode='four',score=t,block_lengths=tuple(map(len,blocks)))
    if len(idx)>max_tests:
        if 'score' not in res:
            res['mode']='test cap'
    elif force or 'score' not in res:
        # If the first projection leaves v unchanged, its test can be dropped
        # on whichever arm receives it, before forming the overlap.
        while idx and read.moment(idx[0],idx[0])==1:
            idx.pop(0)
        if not idx:
            a=b=F(1)
            res['mode']='fixed'
        elif read.moment(idx[0],idx[0])==0:
            a=b=F(0)
            res['mode']='annihilated'
        else:
            if 'score' not in res:
                res['mode']='term cap'
            for anchor in sorted({read.targets[i] for i in idx}):
                gram=lifted(read,idx,anchor)
                if gram is None:
                    break
                lo,hi=energy(gram)
                a,b=max(a,lo),min(b,hi)
                res['mode']='joint'
                if a==b:
                    break
    if flip:
        a,b=-b,-a
    lo=max(prior['lower'],(1-b)/2)
    hi=min(prior['upper'],(1-a)/2)
    if lo>hi:
        raise ArithmeticError('incompatible enclosures')
    no,yes=lo<=F(1,3),hi>=F(2,3)
    label=('UNRESOLVED' if yes else 'NO') if no else ('YES' if yes else 'GAP')
    res.update(lower=lo,upper=hi,label=label,queries=len(read.cache),attempts=read.attempts,peak_terms=read.peak)
    return res
