"""Gate-only bounds. SciPy proposes a proof. The rational verifier needs no SciPy."""
from fractions import Fraction as Q
from itertools import product
from math import isfinite
from bqp_experiment_v5 import normalize, local_bits, global_bits, local_rotation


def compact(circuit, output, simplify):
    gates = normalize(circuit,output,0)
    if simplify:
        # The allowed gates are involutions. Crossing disjoint gates is exact.
        keep = []
        for g in gates:
            touched=set(g[1:])
            for i in reversed(range(len(keep))):
                if touched.intersection(keep[i][1:]):
                    if keep[i]==g:
                        del keep[i]
                    else:
                        keep.append(g)
                    break
            else:
                keep.append(g)
        gates=keep
    idx={q:i for i,q in enumerate(sorted({output}|{q for g in gates for q in g[1:]}))}
    return [(g[0],*(idx[q] for q in g[1:])) for g in gates], idx[output]


def rotation(g,p):
    x,z=p
    qs=g[1:]
    mask=sum(1<<j for j in qs)
    if not (x|z)&mask:
        return {p:Q(1)}
    e,rows=local_rotation(g[0],local_bits(x,qs),local_bits(z,qs),len(qs))
    return {((x&~mask)|global_bits(u,qs),(z&~mask)|global_bits(v,qs)):Q(c,1<<e)
            for u,v,c in rows}


def menus(gates,o,cap):
    """Prefer words reached from the readout. An omitted question has no assigned value."""
    live={(0,1<<o):Q(1)}
    lists=[]
    for g in reversed(gates):
        local=set()
        # Products of local X and Z axes, with either axis allowed to be absent.
        for axes in product(range(3),repeat=len(g)-1):
            x=sum(1<<q for a,q in zip(axes,g[1:]) if a==1)
            z=sum(1<<q for a,q in zip(axes,g[1:]) if a==2)
            if x|z:
                local.add((x,z))
        mask=sum(1<<j for j in g[1:])
        hit={p for p in live if (p[0]|p[1])&mask}
        lists.append(sorted(local|hit))
        earlier={p:v for p,v in live.items() if p not in hit}
        for p in hit:
            for w,v in rotation(g,p).items():
                add(earlier,w,v*live[p])
        order=sorted(earlier,key=lambda p:(-abs(earlier[p]),p))
        live={p:earlier[p] for p in order[:cap]}
    return lists[::-1]


def add(row,key,value):
    row[key]=row.get(key,0)+value
    if not row[key]:
        del row[key]


def build(circuit,output,cap=12,simplify=True,positivity=True):
    """Return names, rows (coefficients, upper bound, equality), and readout index."""
    if type(cap) is not int or cap<0:
        raise ValueError('invalid cap')
    gates,o=compact(circuit,output,simplify)
    menus_by_gate=menus(gates,o,cap)
    names={}
    rows=[]
    last={}
    def key(p):
        x,z=p
        support=x|z
        t=0
        while support:
            bit=support & -support
            t=max(t,last.get(bit,0))
            support^=bit
        name=(t,x,z)
        if name not in names:
            j=names[name]=len(names)
            if not t:
                rows.append(({j:1},int(not x),True))
            rows.extend([({j:v},1,False) for v in (-1,1)])
        return names[name]
    def joint(qs):
        if not positivity:
            return
        # -sum(nonempty terms) <= 1 from product_j(I + sign_j * axis_j) >= 0.
        for axes in product((1,2),repeat=len(qs)):
            words=[]
            for s in range(1,1<<len(qs)):
                x=z=0
                for i,(a,q) in enumerate(zip(axes,qs)):
                    if (s>>i)&1:
                        if a==1:
                            x|=1<<q
                        else:
                            z|=1<<q
                words.append((s,key((x,z))))
            for neg in range(1<<len(qs)):
                row={j:(1 if (s&neg).bit_count()%2 else -1) for s,j in words}
                rows.append((row,1,False))
    for t,(g,menu) in enumerate(zip(gates,menus_by_gate),1):
        joint(g[1:])
        eqs=[]
        for p in menu:
            eqs.append((p,{key(w):-v for w,v in sorted(rotation(g,p).items())}))
        for q in g[1:]:
            last[1<<q]=t
        for p,r in eqs:
            add(r,key(p),1)
            rows.append((r,0,True))
        joint(g[1:])
    readout=key((0,1<<o))
    return names,rows,readout


def check_rows(system,bit,proof):
    """Exact upper bound on Pr[output != bit], using a weighted sum of gate facts."""
    names,rows,out=system
    if bit not in (0,1):
        raise ValueError('invalid bit')
    residual={out:(1 if bit else -1)}
    cost=Q(0)
    for i,w in proof.items():
        if type(i) is not int or not 0<=i<len(rows) or type(w) not in (int,Q):
            raise ValueError('invalid proof entry')
        row,b,eq=rows[i]
        if w<0 and not eq:
            raise ValueError('negative multiplier on inequality')
        cost+=w*b
        for j,v in row.items():
            add(residual,j,-v*w)
    # All remaining names are means of signs in [-1,1].
    return (1+cost+sum(map(abs,residual.values()),Q(0)))/2


def verify(circuit,output,bit,proof,**settings):
    return check_rows(build(circuit,output,**settings),bit,proof)


def propose(system,bit):
    """Solve directly for multipliers. Numerical output alone never certifies."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    names,rows,out=system
    ri,ci,data=[],[],[]
    bounds=[]
    costs=[]
    for i,(row,b,eq) in enumerate(rows):
        costs.append(b)
        bounds.append((None if eq else 0,None))
        for j,v in row.items():
            ri.append(j)
            ci.append(i)
            data.append(float(v))
    target=[0]*len(names)
    target[out]=1 if bit else -1
    mat=coo_matrix((data,(ri,ci)),shape=(len(names),len(rows))).tocsc()
    opt=linprog(costs,A_eq=mat,b_eq=target,bounds=bounds,method='highs')
    if not opt.success or not all(map(isfinite,opt.x)):
        return None
    proof={}
    for i,w in enumerate(opt.x):
        if w and (w>0 or rows[i][2]):
            a=Q(float(w)).limit_denominator(1<<24)
            if a:
                proof[i]=a
    return proof


def decide(circuit,output=0,**settings):
    """On the promise, wrong probability < 2/3 excludes the other answer."""
    system=build(circuit,output,**settings)
    for bit in (0,1):
        proof=propose(system,bit)
        if proof is not None:
            upper=check_rows(system,bit,proof)
            if upper<Q(2,3):
                return bit,upper,proof
    return None
