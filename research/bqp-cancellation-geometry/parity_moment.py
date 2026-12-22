"""Promise certificates from a transported integer count. Standard library only."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from bqp_experiment_v5 import normalize, local_bits, global_bits, local_rotation, parity
from switch_readout import phase_decomposition

ZERO = (0,0)


def plus(d,key,value):
    new = d.get(key,0)+value
    if new:
        d[key] = new
    else:
        d.pop(key,None)


def add(d,src,factor):
    for key,c in src.items():
        plus(d,key,factor*c)


def rotate(image,gate):
    op,*qs=gate
    mask=sum(1<<q for q in qs)
    d={}
    for (x,z),value in image.items():
        if not (x|z)&mask:
            plus(d,(x,z),value)
            continue
        e,terms=local_rotation(op,local_bits(x,qs),local_bits(z,qs),len(qs))
        for u,v,c in terms:
            word=(x&~mask)|global_bits(u,qs),(z&~mask)|global_bits(v,qs)
            plus(d,word,value*F(c,1<<e))
    return d


def constrain(columns,gate,width):
    # Each surviving column has coefficient one on its own free wire, and
    # zero on the other free wires. Removing a pivot preserves this invariant.
    heavy=set()
    for q,(origin,image) in list(columns.items()):
        m=rotate(image,gate)
        columns[q]=origin,m
        heavy.update(w for w in m if (w[0]|w[1]).bit_count()>width)
    for w in sorted(heavy):
        pivot=next((q for q,(_,m) in columns.items() if w in m),None)
        if pivot is None:
            continue
        o,m=columns.pop(pivot)
        for a,b in columns.values():
            if w in b:
                ratio=-F(b[w],m[w])
                add(a,o,ratio)
                add(b,m,ratio)


def sign_candidates(columns,limit):
    if not columns:
        return
    if len(columns)<=limit:
        choices=((1,)+tail for tail in product((1,-1),repeat=len(columns)-1))
    else:
        # A single heuristic choice outside the complete enumeration range.
        choices=[(1,)*len(columns)]
    for signs in choices:
        weights={}
        for s,(origin,_) in zip(signs,columns.values()):
            add(weights,origin,s)
        # Missing entries are zeros, ruled out by the caller's size test.
        if all(abs(x)==1 for x in weights.values()):
            yield signs,weights


def moments(image,live,projector=False):
    """Compress to fresh |0> inputs AFTER squaring. Group by flipped fresh bits."""
    rows=defaultdict(dict)
    for (x,z),v in image.items():
        plus(rows[x&~live],(x&live,z&live),v)
    if projector:
        # A single positive bit remains idempotent under conjugation.
        return rows.get(0,{}),rows.get(0,{})
    second={}
    for row in rows.values():
        for (x,z),a in row.items():
            for (u,v),b in row.items():
                # (X^x Z^z)^T (X^u Z^v)
                plus(second,(x^u,z^v),-a*b if parity(z&(x^u)) else a*b)
    return rows.get(0,{}),second


def certificate(first,second,m,flip):
    """Minimize the scalar plus absolute Pauli tail over feasible integer centers."""
    a,b=first.get(ZERO,0),second.get(ZERO,0)
    best=None
    # Identity coefficient >= (h-a)^2 by the mean-square inequality.
    for h in (a//1,a//1+1):
        h=int(h)
        if abs(h)>m or b-2*h*a+h*h>=F(2,3):
            continue
        r=dict(second)
        add(r,first,-2*h)
        plus(r,ZERO,h*h)
        cost=sum(map(abs,r.values()),F())
        if cost<F(2,3) and (best is None or cost<best[0]):
            best=(cost,h,len(r))
    if best:
        cost,h,terms=best
        lo,hi=(1-cost,F(1)) if (h&1)^flip else (F(),cost)
        return lo,hi,dict(center=h,bound=cost,gram_terms=terms)


def bound(circuit,output,*,width=7,free_limit=3,mask=None):
    """Return [lo,hi] and witness. Zero input. Optional mask selects a Z parity.
    The search uses the largest trailing parity, then the completely peeled one.
    """
    if width<1 or free_limit<1:
        raise ValueError('positive budgets required')
    gates=normalize(circuit,output,0)
    wires={output}|{q for g in gates for q in g[1:]}
    if mask is None:
        selected={output}
    else:
        if mask<=0:
            raise ValueError('nonempty mask required')
        selected={q for q in wires if mask>>q&1}
        if sum(1<<q for q in selected)!=mask:
            raise ValueError('mask includes a wire outside this circuit')
    sites=sorted(wires)
    pos={q:i for i,q in enumerate(sites)}
    gates=[(op,*(pos[q] for q in qs)) for op,*qs in gates]
    live=[0]
    for g in gates:
        live.append(live[-1]|sum(1<<q for q in g[1:]))
    chosen={pos[q] for q in selected}
    flip=0
    start=len(gates)
    largest=(start,tuple(sorted(chosen)),flip)
    while start and gates[start-1][0] in ('CX','X'):
        start-=1
        g=gates[start]
        if g[-1] in chosen:
            if g[0]=='CX':
                chosen.symmetric_difference_update({g[1]})
            else:
                flip^=1
        if len(chosen)>len(largest[1]):
            largest=(start,tuple(sorted(chosen)),flip)
    peeled=(start,tuple(sorted(chosen)),flip)
    attempts=0
    for end,readout,flip in dict.fromkeys([largest,peeled]):
        columns={q:({q:F(1)},{ZERO:F(1,2),(0,1<<q):F(-1,2)}) for q in readout}
        for i in range(end,-1,-1):
            if i!=end:
                constrain(columns,gates[i],width)
            if not columns:
                break
            # If all readout wires are unrestricted the error can attain one.
            if i==end and all(live[i]>>q&1 for q in readout):
                continue
            # A gate wholly inside the unrestricted register does not change
            # the spectrum, but CAN change the Pauli norm bound. Test every cut.
            for signs,weights in sign_candidates(columns,free_limit):
                if len(weights)!=len(readout):
                    continue
                attempts+=1
                image={}
                for s,(_,m) in zip(signs,columns.values()):
                    add(image,m,s)
                # Without any action on fresh bits the entire spectrum survives.
                # The signed count has eigenvalues of both parities.
                if all(not (x|z)&~live[i] for x,z in image):
                    continue
                ans=certificate(*moments(image,live[i],len(readout)==1),len(readout),flip)
                if ans:
                    lo,hi,data=ans
                    data.update(cut=i,end=end,free=len(columns),tries=attempts,
                                weights={sites[q]:int(w) for q,w in weights.items()},
                                flip=flip,terms=len(image))
                    return lo,hi,data
    return F(0),F(1),dict(tries=attempts)


def classify(lo,hi):
    if lo>F(1,3) and hi<F(2,3):
        return 'GAP'
    if hi<F(2,3):
        return 'NO'
    if lo>F(1,3):
        return 'YES'
    return 'UNRESOLVED'


def coupled_bound(circuit,output,*,block_limit=6,**options):
    """Convert independent component probabilities into a sign product interval."""
    sign,widths,pending=phase_decomposition(circuit,output,block_limit)
    if sign is None:
        return F(0),F(1),[]
    a=b=sign
    evidence=[]
    for gates,mask in pending:
        lo,hi,data=bound(gates,(mask&-mask).bit_length()-1,mask=mask,**options)
        vals=[v*(1-2*p) for v in (a,b) for p in (lo,hi)]
        a,b=min(vals),max(vals)
        evidence.append(data)
    return (1-b)/2,(1-a)/2,evidence
