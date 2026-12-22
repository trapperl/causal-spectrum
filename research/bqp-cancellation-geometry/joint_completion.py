"""Joint Gram bounds on projection words. Floating search, rational verification.

A word lists projection IDs in chronological order. An observation is
(low, high, [(weight,word),...]) for a weighted sum of unflipped signs.
No external solver is used by verify().
"""
from fractions import Fraction as F
from math import lcm
from bqp_experiment_v5 import normalize
from influence_space import compile_actions
from collective_influence import decision


def add(A,B,k=1):
    for ij,value in B.items():
        A[ij] = A.get(ij,0)+value*k
        if not A[ij]:
            del A[ij]


def gram(i,j):
    # Store coefficients of upper triangular entries, including both halves.
    return {(min(i,j),max(i,j)):F(1)}


class Model:
    def __init__(self,word,observations=()):
        observations = [(F(a),F(b),list(terms)) for a,b,terms in observations]
        edges = {}
        ends = {}
        relations = []
        def append(path):
            last = None
            for op in path:
                key = (last,op)
                if key not in edges:
                    edges[key] = len(edges)+1
                    relations.append((op,last or 0,edges[key]))
                last = edges[key]
            ends[last or 0] = True
            return last or 0
        self.target = gram(0,append(word))
        self.eq,self.ge = [],[]
        unit = gram(0,0)
        for a,b,terms in observations:
            if a>b:
                raise ValueError('empty observation')
            objective = {}
            for w,path in terms:
                add(objective,gram(0,append(path)),F(w))
            lo,hi = dict(objective),{}
            add(lo,unit,-a)
            add(hi,unit,b)
            add(hi,objective,-1)
            if a==b:
                self.eq.append(lo)
            else:
                self.ge.extend([lo,hi])
        # Rejected vectors at an occurrence are orthogonal to every output
        # of the same projection, including outputs in auxiliary paths.
        for op,parent,i in relations:
            for other,_,j in relations:
                if op==other:
                    row = gram(parent,j)
                    add(row,gram(i,j),-1)
                    self.eq.append(row)
        self.n = len(edges)+1
        # The squared input norm plus the energy of every root-to-end path.
        # This form is positive definite and has known value on feasible data.
        R = dict(unit)
        parent = {i:p for op,p,i in relations}
        for i in ends:
            add(R,gram(i,i))
            while i:
                j = parent[i]
                add(R,gram(i,i))
                add(R,gram(j,j))
                add(R,gram(j,i),-2)
                i = j
        self.energy = {ij:t/(len(ends)+1) for ij,t in R.items()}


def matrix_form(model,sign,weights):
    if sign not in (-1,1) or len(weights)!=len(model.eq)+len(model.ge):
        raise ValueError('invalid witness size or sign')
    out = {}
    add(out,model.target,sign)
    for i,(row,k) in enumerate(zip(model.eq+model.ge,weights)):
        if i>=len(model.eq) and k<0:
            raise ValueError('negative inequality multiplier')
        add(out,row,F(k))
    return out


def verify(model,sign,weights,upper):
    """Prove sign*target <= upper via exact positive definite elimination."""
    test = {}
    add(test,model.energy,F(upper))
    add(test,matrix_form(model,sign,weights),-1)
    den = lcm(*(x.denominator for x in test.values()))
    n = model.n
    A = [[0]*n for _ in range(n)]
    for (i,j),x in test.items():
        A[i][j] = A[j][i] = int(den*x)*(2 if i==j else 1)
    prev = 1
    for i in range(n):
        p = A[i][i]
        if p<=0:
            return False
        for j in range(i+1,n):
            for k in range(j,n):
                A[j][k] = (p*A[j][k]-A[i][j]*A[i][k])//prev
        prev = p
    return True


def search(model,sign,iterations=120):
    """Propose a certificate with NumPy/SciPy. No numeric eigenvalue is trusted."""
    import numpy as np
    from scipy.optimize import minimize
    def matrix(row):
        A = np.zeros((model.n,model.n))
        for (i,j),c in row.items():
            A[i,j] += float(c)/2
            A[j,i] += float(c)/2
        return A
    W = np.linalg.inv(np.linalg.cholesky(matrix(model.energy)))
    def transform(form):
        A = W @ matrix(form) @ W.T
        return (A+A.T)*0.5
    C = sign*transform(model.target)
    rows = model.eq+model.ge
    if not rows:
        return F(1),None
    A = np.stack([transform(row) for row in rows])
    scale = np.maximum(1,np.linalg.norm(A,axis=(1,2)))
    A /= scale[:,None,None]
    def objective(y):
        mat = C+np.einsum('i,ijk->jk',y,A)
        vals,V = np.linalg.eigh(mat)
        probs = np.exp((vals-vals[-1])/temp)
        z = probs.sum()
        grad = (V*(probs/z)) @ V.T
        return vals[-1]+temp*np.log(z),np.einsum('ijk,jk->i',A,grad)
    limits = [(None,None)]*len(model.eq)+[(0,None)]*len(model.ge)
    y = np.zeros(len(rows))
    best = (F(1),None)
    for temp in (0.025,0.001,0.00002):
        ans = minimize(objective,y,method='L-BFGS-B',jac=True,bounds=limits,
                       options={'maxiter':iterations,'ftol':1e-13})
        y = ans.x
        if not np.isfinite(y).all():
            break
        weights = tuple(F(round(float(t)*(1<<28)),1<<28) for t in y/scale)
        upper = float(np.linalg.eigvalsh(transform(matrix_form(model,sign,weights)))[-1])
        for margin in (1,50,5000):
            u = F(int(np.ceil(upper*10**7))+margin,10**7)
            if u>=best[0]:
                break
            if verify(model,sign,weights,u):
                best = (u,weights)
                break
    return best


def bounds(word,observations=(),*,flip=False,iterations=120):
    """Unconditional probability interval valid under all supplied observations."""
    word = tuple(word)
    if not word:
        return decision(F(1),F(1),flip)
    model = Model(word,observations)
    neg,wneg = search(model,-1,iterations)
    pos,wpos = search(model,1,iterations)
    return dict(decision(-neg,pos,flip),order=model.n,certificates=((-1,neg,wneg),(1,pos,wpos)))


def solve(circuit,output=0,*,limit=36,iterations=120):
    """Only projection identities and their order are used. No overlap queries."""
    mode,flip,_,_,_,ids = compile_actions(normalize(circuit,output,0),output)
    if mode!='masked' or len(ids)>limit:
        return dict(decision(-F(1),F(1)),reason='unsupported mode or length limit')
    # Without observations, the upper sign 1 is attained by identity projections.
    if not ids:
        return decision(F(1),F(1),flip)
    model = Model(ids)
    u,w = search(model,-1,iterations)
    return dict(decision(-u,F(1),flip),order=model.n,certificate=(-1,u,w))
