"""Exact Sudoku counts and two witnesses via binary elimination and shared states."""
from dataclasses import dataclass
from math import isqrt
from .sudoku import start, singles, bitlist, insert
from . import bands


@dataclass(frozen=True)
class Report:
    count: int | None
    solutions: tuple
    binary: int
    free: int
    layers: int
    width: int
    peak: int
    states: int
    merges: int


def column(n,b,i,d):
    r,c = divmod(i,n)
    box = r//b*b+c//b
    return (1<<(n*r+d)) | (1<<(n*n+n*c+d)) | (1<<(2*n*n+n*box+d))


def system(n,domains):
    """One reference digit per cell. Eliminate all binary choices globally."""
    b = isqrt(n)
    rhs = (1<<(3*n*n))-1
    bits = n.bit_length()
    def rows():
        for i,domain in enumerate(domains):
            yield [(column(n,b,i,d.bit_length()-1),d.bit_length()<<(bits*i))
                   for d in bitlist(domain)]
    return reduce_options(rhs,rows())


def reduce_options(rhs,rows):
    """Eliminate binary lists. Each option carries a parity vector and a witness tag."""
    base = 0
    piv = {}
    free = 0
    example = 0
    multi = []
    for i,options in enumerate(rows):
        if not options:
            return None
        a,z = options[0]
        rhs ^= a
        base ^= z
        if len(options)==2:
            v,t = options[1]
            v,t = v^a,t^z
            while v:
                j = v.bit_length()-1
                if j not in piv:
                    piv[j] = (v,t)
                    break
                x,y = piv[j]
                v,t = v^x,t^y
            if not v:
                free += 1
                example = t
        elif len(options)>2:
            multi.append((i,[(v^a,t^z) for v,t in options]))
    order = sorted(piv,reverse=True)
    def quotient(v,t):
        for j in order:
            if (v>>j)&1:
                x,y = piv[j]
                v,t = v^x,t^y
        return v,t
    target,first = quotient(rhs,base)
    layers = [(i,[quotient(v,t) for v,t in opts]) for i,opts in multi]
    return (target,first,example,free,len(piv)+free,layers)


def plan(layers):
    """A pivot inserted at layer j belongs to every suffix starting at or before j."""
    suffix,birth = {},{}
    ranks = [0]*(len(layers)+1)
    for i in reversed(range(len(layers))):
        for v,_ in layers[i][1]:
            j = insert(suffix,v)
            if j>=0:
                birth[j] = i
        ranks[i] = len(suffix)
    prefix = {}
    width = 0
    for i,(_,opts) in enumerate(layers):
        for v,_ in opts:
            insert(prefix,v)
        width = max(width,len(prefix)+ranks[i+1]-ranks[0])
    return width,suffix,birth


def components(layers):
    """Group cells linked by any common bit after binary elimination."""
    parent = {}
    owner = {}
    def root(x):
        while x!=parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i,opts in layers:
        parent[i] = i
        support = 0
        for v,_ in opts:
            support |= v
        for bit in bitlist(support):
            j = owner.setdefault(bit.bit_length()-1,i)
            a,b = root(i),root(j)
            parent[max(a,b)] = min(a,b)
    return sorted(layers,key=lambda layer:root(layer[0]))


def compile_order(n,layers):
    b = isqrt(n)
    def box(item):
        r,c = divmod(item[0],n)
        return r//b,c//b,r,c
    orders = (components(layers),components(sorted(layers,key=box)),layers,sorted(layers,key=lambda t:t[0]%n),sorted(layers,key=box),
              sorted(layers,key=lambda t:len(t[1])))
    return min(((plan(order),order) for order in orders),key=lambda t:t[0][0])


def count_live(n,live,*,limit=None,prune=True):
    """None count at the optional per-layer state limit means restart needed, never zero."""
    digits = (1<<n)-1
    return _count(n,((live>>(n*i))&digits for i in range(n*n)),limit,prune)


def _count(n,domains,limit,prune):
    if limit is not None and (type(limit) is not int or limit<=0):
        raise ValueError('positive state budget required')
    return count_options(n,system(n,domains),n.bit_length(),n*n,limit,prune)


def count_options(n,initial,bits,length,limit,prune=True):
    """Run the same trellis on packed option indices. n guides the layer order."""
    if initial is None:
        return Report(0,(),0,0,0,0,0,0,0)
    target,first,example,free,binary,layers = initial
    (width,suffix,birth),layers = compile_order(n,layers)
    total = peak = 1
    merges = 0
    def possible(v,begin):
        while v:
            j = v.bit_length()-1
            if birth.get(j,-1)<begin:
                return False
            v ^= suffix[j]
        return True
    def report(number,examples):
        def unpack(x):
            return tuple((x>>(bits*i))&((1<<bits)-1) for i in range(length))
        return Report(number,tuple(unpack(x) for x in examples),binary,free,
                      len(layers),width,peak,total,merges)
    # Translate the running key by a known offset. A suffix pivot cannot
    # affect membership until the step at which it disappears from the basis.
    shift = [0]*len(layers)
    while target:
        j = target.bit_length()-1
        if j not in suffix:
            return report(0,())
        shift[birth[j]] ^= suffix[j]
        target ^= suffix[j]
    examples = (first,first^example) if free else (first,)
    current = {0:(1<<free,examples)}
    for i,(_,opts) in enumerate(layers,1):
        following = {}
        for value,(number,prior) in current.items():
            for diff,tag in opts:
                key = value^diff^shift[i-1]
                if prune and not possible(key,i):
                    continue
                if key in following:
                    merges += 1
                else:
                    if limit is not None and len(following)>=limit:
                        return report(None,())
                    total += 1
                cnt,kept = following.get(key,(0,()))
                samples = kept+tuple(x^tag for x in prior[:2-len(kept)])
                following[key] = (cnt+number,samples)
                peak = max(peak,len(following))
        current = following
        if not current:
            break
    return report(*current.get(0,(0,())))


def count(grid,*,limit=None,prune=True):
    n,b = bands.shape(grid)
    if n<=25:
        _,live = start(grid)
        return count_live(n,singles(n,live),limit=limit,prune=prune)
    # Avoid the dense conflict table for large sparse-hole boards.
    state = bands.masks(grid,n,b)
    if not state:
        return _count(n,[0],limit,prune)
    rows,cols,boxes = state
    def domains():
        for i,d in enumerate(grid):
            r,c = divmod(i,n)
            if d:
                yield 1<<(d-1)
            else:
                yield ((1<<n)-1)&~(rows[r]|cols[c]|boxes[r//b*b+c//b])
    return _count(n,domains(),limit,prune)
