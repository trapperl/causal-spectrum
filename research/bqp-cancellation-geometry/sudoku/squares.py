"""Automatically separate an inconsistent placement by a positive quadratic form."""
from collections import Counter
from itertools import combinations

from .arithmetic import parameterize


def canonical(groups):
    return tuple(sorted(set(tuple(sorted(g)) for g in groups)))


def priorities(groups):
    """Rank signed literals by participation in rows without private slack."""
    eqs = canonical(groups)
    degree = Counter(abs(x) for g in eqs for x in g)
    score = Counter(x for g in eqs if all(degree[abs(y)]>1 for y in g) for x in g)
    occurrences = Counter(x for g in eqs for x in g)
    return sorted(occurrences,key=lambda x:(-score[x],-occurrences[x],abs(x),x))


def coordinates(groups, pin=0, excluded=(), count=None):
    """One common affine basis for signed Booleans. z[0]=1. Pin means true."""
    eqs = canonical(groups)
    degree = Counter(abs(x) for g in eqs for x in g)
    if 0 in degree or pin and abs(pin) not in degree:
        raise ValueError('unknown or zero literal')
    ids = sorted(degree,key=lambda x:(degree[x],x))
    pos = {x:i for i,x in enumerate(ids)}
    def equations():
        if count is not None:
            yield {i:1 for i in range(len(ids))},count
        for g in eqs+(((pin,),) if pin else ()):
            row = Counter()
            for x in g:
                row[pos[abs(x)]] += 1 if x>0 else -1
            yield row,1-sum(x<0 for x in g)
    f = parameterize(len(pos),equations())
    keys = sorted(set().union(*(a for a,b in f.values())))
    columns = {key:i+1 for i,key in enumerate(keys)}
    def literal(x):
        a,b = f[pos[abs(x)]]
        form = {columns[j]:v if x>0 else -v for j,v in a.items() if v}
        c = b if x>0 else 1-b
        if c:
            form[0] = c
        return form

    # Every pair (a,b) below represents the equation (a.z)(b.z)=0.
    pairs = [(i,-i) for i in ids]
    conflicts = {tuple(sorted(p)) for g in eqs for p in combinations(g,2)}
    conflicts.update(tuple(sorted(p)) for p in excluded)
    pairs.extend(sorted(conflicts))
    factors = {x:literal(x) for i in ids for x in (i,-i)}
    rows = [(x,y) for x,y in pairs if factors[x] and factors[y]]
    return len(keys)+1,factors,rows


def matrix(n,factors,rows,weights):
    out = [[0]*n for _ in range(n)]
    if len(rows)!=len(weights):
        raise ValueError('wrong certificate length')
    for (x,y),w in zip(rows,weights):
        if type(w) is not int:
            raise ValueError('expected integer weights')
        if w:
            for i,a in factors[x].items():
                for j,b in factors[y].items():
                    v = w*a*b
                    out[i][j] += v
                    out[j][i] += v
    return out


def positive(m):
    """Conservative exact LDL test using downward error bounds on Schur complements."""
    a = [[x<<40 for x in r] for r in m]
    n = len(a)
    for i in range(n):
        p = a[i][i]
        if p<=0:
            return False
        for j in range(i+1,n):
            x = a[i][j]
            for k in range(j,n):
                a[j][k] -= (x*a[i][k])//p
            a[j][j] -= n-i-1
    return True


def verify(groups,pin,weights,excluded=()):
    n,factors,rows = coordinates(groups,pin,excluded)
    return positive(matrix(n,factors,rows,weights))


def discover(groups,pin=0,excluded=(),steps=160):
    return separate(*coordinates(groups,pin,excluded),steps=steps)


def separate(n,factors,rows,steps=160):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.linalg import eigh
    stats = {'dimension':n,'products':len(rows),'calls':0}
    if not rows or n>320 or n*(len(rows)+len(factors))>6000000:
        return None,stats
    # Whiten using the original affine coordinates to avoid a poorly scaled basis.
    keys = sorted(factors)
    index = {x:j for j,x in enumerate(keys)}
    forms = np.zeros((len(keys),n))
    for x in keys:
        for i,c in factors[x].items():
            forms[index[x],i] = c
    a = np.linalg.qr(forms,mode='reduced')[0]
    l,r = np.array([(index[x],index[y]) for x,y in rows]).T
    u,v = a[l],a[r]
    scale = np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
    if np.any(scale<1e-18):
        return None,stats
    class Success(Exception):
        pass
    def objective(w):
        stats['calls'] += 1
        m = (u.T*(w/scale))@v
        eig,P = eigh(m+m.T,driver='evd',check_finite=False)
        stats['margin'] = float(eig[0])
        if eig[0]>1e-7:
            ww = w/scale
            for power in (14,28,44):
                coef = np.rint(ww*(2**power/np.max(np.abs(ww)))).astype(int).tolist()
                if positive(matrix(n,factors,rows,coef)):
                    raise Success(coef)
        neg = eig<1
        vals = eig[neg]-1
        q = P[:,neg]
        grad = np.sum(((u@q)*vals)*(v@q),axis=1)
        return .5*float(vals@vals),2*grad/scale
    try:
        minimize(objective,np.zeros(len(rows)),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=steps,maxcor=12,ftol=1e-13,gtol=1e-10))
    except Success as ok:
        return ok.args[0],stats
    return None,stats
