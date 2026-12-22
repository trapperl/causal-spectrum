"""An exact projected perceptron for sparse positive square certificates.

No SDP library or numerical tolerance. A step budget limits discovery only.
"""
from fractions import Fraction
from math import lcm
from .focus import induced


def coordinates(g):
    return [(i,i) for i in range(len(g))]+[
        (i,j) for i,nb in enumerate(g) for j in sorted(nb) if i<j]


def witness(n,coords,weights):
    """Fraction-free symmetric elimination. Return v with v^T M v <= 0, or None."""
    a = [[0]*n for _ in range(n)]
    for (i,j),x in zip(coords,weights,strict=True):
        a[i][j] = a[j][i] = x
    prev = 1
    for i in range(n):
        p = a[i][i]
        if p<=0:
            v = [0]*n
            v[i] = 1
            for j in range(i-1,-1,-1):
                v[j] = -sum(a[j][k]*v[k] for k in range(j+1,i+1))/Fraction(a[j][j])
            d = lcm(*(x.denominator for x in v))
            return [int(x*d) for x in v]
        for j in range(i+1,n):
            for k in range(j,n):
                a[j][k] = (p*a[j][k]-a[i][j]*a[i][k])//prev
        prev = p
    return None


def cost(n,k,w):
    return (k-1)*sum(w[:n])-2*sum(w[n:])


def verify(g,k,w):
    coords = coordinates(g)
    if len(w)!=len(coords) or not all(type(x)==int for x in w):
        return False
    n = len(g)
    return cost(n,k,w)==0 and witness(n,coords,w) is None


def bound(n,k):
    """Theoretical worst case for simulating every accepted phase square subset."""
    u = (1<<40)*(1+n*n)*n*(n+k)
    return 9*(16*n**3*u**4)**2


def search(g,k,budget):
    """Either return a proof or stop inconclusively after at most budget updates."""
    n = len(g)
    if type(budget)!=int or budget<0 or k<2:
        raise ValueError('invalid budget or palette')
    if n<=k:
        return None
    coords = coordinates(g)
    c = [k-1]*n+[-1]*(len(coords)-n)
    norm = cost(n,k,c)
    # Store the iterate in integer units of 1 / (den * norm).
    den = 1
    w = [0]*len(c)
    for step in range(budget+1):
        v = witness(n,coords,w)
        if v is None:
            return w
        if step==budget:
            break
        unit = 1<<(8*n*(step+1)).bit_length()
        size = sum(x*x for x in v)
        b = [unit*v[i]*v[j]//size for i,j in coords]
        dot = cost(n,k,b)
        w = [(unit//den)*old+norm*x-dot*y for old,x,y in zip(w,b,c)]
        den = unit
    return None


def find(g,k,budget,*,trim=True):
    """Keep only vertices needed to retain a verifiable certificate."""
    w = search(g,k,budget)
    if w is None:
        return None
    part = list(range(len(g)))
    if trim:
        for i in reversed(range(len(g))):
            smaller = [j for j in part if j!=i]
            new = search(induced(g,smaller),k,budget)
            if new is not None:
                part,w = smaller,new
    if not verify(induced(g,part),k,w):
        raise ArithmeticError('bad weighted certificate')
    return part,w
