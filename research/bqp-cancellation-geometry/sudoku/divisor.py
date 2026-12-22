"""Produce checkable modular obstructions to signed exactly-one equations."""
from .arithmetic import bezout


def mix(x,a,y,b,n):
    z = {i:(v*a)%n for i,v in x.items()}
    for i,v in y.items():
        z[i] = (z.get(i,0)+v*b)%n
    return {i:v for i,v in z.items() if v}


def row(g):
    # Coordinate 0 holds the constant in (sum of literal values) - 1.
    out = {0:-1}
    for x in g:
        if x<0:
            out[0] += 1
        out[abs(x)] = out.get(abs(x),0)+(1 if x>0 else -1)
    return out


def check(groups,n,weights,*,encode=row):
    """A nonzero constant in the row span forbids a Boolean solution."""
    if type(n)!=int or n<2:
        return False
    out = {}
    for i,w in weights.items():
        if type(i)!=int or not 0<=i<len(groups) or type(w)!=int:
            return False
        out = mix(out,1,encode(groups[i]),w,n)
    return set(out)=={0}


def refute(groups,n,*,encode=row):
    """Eliminate modulo n without assuming that any nonzero pivot is invertible."""
    if type(n)!=int or n<2:
        raise ValueError('invalid modulus')
    piv = {}
    for j,g in enumerate(groups):
        v = mix({},0,encode(g),1,n)
        proof = {j:1}
        while len(v)>int(0 in v):
            i = min(k for k in v if k)
            a = v[i]
            h,u,p = piv.get(i,(n,{},{}))
            if a%h==0:
                v = mix(v,1,u,-(a//h),n)
                proof = mix(proof,1,p,-(a//h),n)
            else:
                # Replace the two rows by a gcd pivot and a row with zero
                # in column i. An unused pivot represents n times a unit.
                d,s,t = bezout(h,a)
                piv[i] = d,mix(u,s,v,t,n),mix(p,s,proof,t,n)
                v = mix(v,h//d,u,-(a//d),n)
                proof = mix(proof,h//d,p,-(a//d),n)
        if v:
            if not check(groups,n,proof,encode=encode):
                raise ArithmeticError('invalid modular witness')
            return proof
    return None
