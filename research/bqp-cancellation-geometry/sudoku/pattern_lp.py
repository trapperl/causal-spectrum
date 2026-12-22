"""Compile every mapped pattern of bounded treewidth and integer vertex weight.

For small host graphs only. No pattern size bound or list of candidate patterns.
The mathematical LP uses exact arithmetic. SciPy proposes dual certificates here.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from math import lcm


def insert(mask,i):
    low = (1<<i)-1
    return (mask&low) | ((mask&~low)<<1)


def introduce(p,i,W):
    bit = 1<<i
    def remove(s):
        return (s&(bit-1)) | ((s>>(i+1))<<i)
    return tuple(p[remove(s)]+W*bool(s&bit) for s in range(2*len(p)))


def edge(p,i,j):
    return tuple(max(p[s&~(1<<i)],p[s&~(1<<j)]) for s in range(len(p)))


def forget(p,i,w,W):
    out = []
    for s in range(len(p)//2):
        r = insert(s,i)
        out.append(max(p[r],p[r|(1<<i)]-W+w))
    return out[0],tuple(v-out[0] for v in out)


def join(p,q,W):
    # Optimize over the allowed common boundary, then drop unshared selections.
    out = [p[s]+q[s]-s.bit_count()*W for s in range(len(p))]
    for bit in range(len(p).bit_length()-1):
        for s in range(len(p)):
            if s&(1<<bit):
                out[s] = max(out[s],out[s^(1<<bit)])
    return tuple(out)


def compile_lp(model,k,W=1):
    """Return sparse inequality rows and column count. First n columns are x."""
    if k<0 or W<1:
        raise ValueError('nonnegative width and positive weight cap required')
    n = len(model.adj)
    index = {}
    states = []
    done = defaultdict(list)
    def state(f,p):
        key = (f,p)
        if key not in index:
            index[key] = n+len(states)
            states.append(key)
        return index[key]
    empty = state((),(0,))
    rows = []
    def emit(lhs,bound):
        terms = Counter()
        for col,a in lhs:
            if col!=empty:
                terms[col] += a
        row = tuple((col,a) for col,a in terms.items() if a)
        if row:
            rows.append((row,bound))
    for v in range(n):
        emit([(v,1)],1)
    # Iterating the growing work list generates only reachable states.
    for f,p in states:
        u = index[f,p]
        b = len(f)
        if b<=k:
            for i in range(b+1):
                q = introduce(p,i,W)
                for v in range(n):
                    t = state(f[:i]+(v,)+f[i:],q)
                    emit([(u,1),(t,-1)],0)
        for i,j in combinations(range(b),2):
            if f[i] in model.adj[f[j]]:
                t = state(f,edge(p,i,j))
                emit([(u,1),(t,-1)],0)
        for i,v in enumerate(f):
            for w in range(W+1):
                gain,q = forget(p,i,w,W)
                t = state(f[:i]+f[i+1:],q)
                emit([(u,1),(t,-1),(v,w)],gain)
        done[f].append((u,p))
        for v,q in done[f]:
            t = state(f,join(p,q,W))
            emit([(u,1),(v,1),(t,-1)],0)
    return rows,n+len(states)


def verify(model,lp,proof):
    """The caller builds lp from the host. Empty state has been eliminated."""
    if not proof:
        return False
    rows,size = lp
    scale,terms = proof
    if type(scale) is not int or scale<=0:
        return False
    coef = [0]*size
    cost = 0
    for i,a in terms:
        if type(i) is not int or not 0<=i<len(rows) or type(a) is not int or a<=0:
            return False
        row,rhs = rows[i]
        for j,c in row:
            coef[j] += a*c
        cost += rhs*a
    n = len(model.weight)
    # x >= 0, all open-state potentials <= 0.
    return (all(coef[i]>=scale*w for i,w in enumerate(model.weight))
            and all(c<=0 for c in coef[n:]) and cost<scale*model.target)


def solve(model,lp):
    """Return numerical optimum and an optional exact proof of a strict bound."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    rows,size = lp
    n = len(model.weight)
    col,values,ptr,rhs = [],[],[0],[]
    for row,b in rows:
        for j,a in row:
            col.append(j)
            values.append(a)
        ptr.append(len(col))
        rhs.append(b)
    A = csr_matrix((values,col,ptr),shape=(len(rows),size))
    fit = linprog([-w for w in model.weight]+[0]*(size-n),A_ub=A,b_ub=rhs,
                  bounds=[(0,None)]*n+[(None,0)]*(size-n),method='highs')
    if not fit.success:
        return None,None
    for cap in (64,4096,1000000):
        q = [(i,Fraction(-float(a)).limit_denominator(cap))
             for i,a in enumerate(fit.ineqlin.marginals) if a<0]
        scale = lcm(*(v.denominator for _,v in q))
        proof = [scale,[[i,int(scale*v)] for i,v in q if v]]
        if verify(model,lp,proof):
            return -fit.fun,proof
    return -fit.fun,None
