"""Learn a cyclic coordinate directly from a graph of conflicting omissions."""
from fractions import Fraction
from itertools import combinations,product

from . import arithmetic
from .sudoku import forms,insert


def directions(h):
    """Equate consecutive directed steps on shortest odd cycles by the parity kernel."""
    from .odd_layers import distances
    dist = [distances(h,i) for i in range(len(h))]
    q = min((row[2*i+1] for i,row in enumerate(dist)),default=1)
    if q>len(h):
        return
    ids = {(i,j):a for a,(i,j) in enumerate(
        ((i,j) for i,nb in enumerate(h) for j in sorted(nb) if i<j),1)}
    pins = {}
    def bit(i,j):
        return (1<<ids[min(i,j),max(i,j)]) | int(i>j)
    for j,nb in enumerate(h):
        for i,k in combinations(sorted(nb),2):
            if dist[i][2*k+1]==q-2:
                insert(pins,bit(i,j)^bit(j,k))
    f = forms(pins,len(ids))
    if f is None:
        return
    tags = [{} for _ in h]
    for (i,j),a in ids.items():
        x = f[a]
        key = (x.bit_length()-1)*(-1 if x&1 else 1)
        tags[i][j],tags[j][i] = key,-key
    return q,tags


def squares(h,tags):
    """Directed sums on squares are integer zero for any odd clock of length >= 3."""
    for a,c in combinations(range(len(h)),2):
        for b,d in combinations(sorted(h[a]&h[c]),2):
            if a<b:
                yield tags[a][b],tags[b][c],tags[c][d],tags[d][a]


def reduce_steps(h,tags):
    """Return linear expressions in free original signs. Each free value must be +/-1."""
    piv = {}
    for square in squares(h,tags):
        row = {}
        for k in square:
            arithmetic.add(row,{abs(k):1},1 if k>0 else -1)
        while row:
            i = min(row)
            if i not in piv:
                v = row.pop(i)
                piv[i] = {j:Fraction(-a,v) for j,a in row.items()}
                break
            arithmetic.add(row,piv[i],row.pop(i))
    keys = {abs(k) for nb in tags for k in nb.values()}
    free = sorted(keys-set(piv))
    expr = {k:{i:1} for i,k in enumerate(free)}
    for i in sorted(piv,reverse=True):
        expr[i] = {}
        for j,a in piv[i].items():
            arithmetic.add(expr[i],expr[j],a)
    return len(free),expr


def axes(tags,expr):
    """Identify edges that are copies or reversals of individual free directions."""
    units = {}
    for k,row in expr.items():
        if len(row)!=1:
            return
        j,a = next(iter(row.items()))
        if abs(a)!=1:
            return
        units[k] = (j+1)*int(a)
    return [{j:units[abs(k)]*(1 if k>0 else -1) for j,k in nb.items()} for nb in tags]


def integrate(steps):
    """Lift along a spanning forest. All remaining edges give closed-walk offsets."""
    pos = [None]*len(steps)
    loops = set()
    for root in range(len(steps)):
        if pos[root] is not None:
            continue
        pos[root] = {}
        queue = [root]
        for i in queue:
            for j,k in steps[i].items():
                if pos[j] is not None and i>j:
                    continue
                row = dict(pos[i])
                arithmetic.add(row,{abs(k)-1:1},1 if k>0 else -1)
                if pos[j] is None:
                    pos[j] = row
                    queue.append(j)
                else:
                    arithmetic.add(row,pos[j],-1)
                    if row:
                        sign = 1 if row[min(row)]>0 else -1
                        loops.add(tuple((x,sign*y) for x,y in sorted(row.items())))
    return pos,sorted(loops)


def periods(d,loops):
    """Project the integral span of all loop offsets onto each direction."""
    equations = [{j:1} for j in range(d)]
    for a,loop in enumerate(loops,d):
        for j,x in loop:
            equations[j][a] = -x
    result = arithmetic.project(d+len(loops),((r,0) for r in equations))
    return [result[j][1] for j in range(d)]


def signs(d,q,loops,limit):
    """Choose signs closing all loops. Forget each congruence after its last term."""
    constraints = set()
    for loop in loops:
        terms = tuple((i,a%q) for i,a in loop if a%q)
        if terms:
            constraints.add(min(terms,tuple((i,q-a) for i,a in terms)))
    if not constraints:
        return [1]*d
    rows = list(map(dict,sorted(constraints)))
    ends = [max(r) for r in rows]
    todo = {tuple(0 for r in rows):0}
    for i in range(d):
        out = {}
        for state,mask in todo.items():
            for s in (1,-1):
                z = tuple((x+s*r.get(i,0))%q for x,r in zip(state,rows))
                if any(x and i==last for x,last in zip(z,ends)):
                    continue
                out.setdefault(z,mask|(int(s<0)<<i))
                if len(out)>limit:
                    return
        todo = out
    if todo:
        mask = next(iter(todo.values()))
        return [-1 if mask>>j&1 else 1 for j in range(d)]


def cyclic(h,q,values):
    return (type(q)==int and 3<=q<=len(h) and q%2==1 and len(values)==len(h)
            and all(type(x)==int and 0<=x<q for x in values)
            and all((values[i]-values[j])%q in (1,q-1)
                    for i,nb in enumerate(h) for j in nb))


def discover(h):
    """No modulus, dimension, target size or product structure is supplied."""
    data = directions(h)
    if data is None:
        return
    q,tags = data
    d,expr = reduce_steps(h,tags)
    if any(not row for row in expr.values()):
        return  # A forced zero cannot be a unit step.
    record = dict(modulus=q,orbits=len(expr),dimension=d)
    direct = axes(tags,expr)
    if direct is not None:
        pos,loops = integrate(direct)
        period = periods(d,loops)
        independent = all(p%q==0 for p in period)
        pick = [1]*d if independent else signs(d,q,loops,len(h)**2)
        if pick is None:
            return
        values = [sum(a*pick[j] for j,a in row.items())%q for row in pos]
        record.update(periods=period,signs=pick)
        if independent:
            record['coordinates'] = [[row.get(j,0)%q for j in range(d)] for row in pos]
    else:
        if d>2*len(h).bit_length():
            return
        for pick in product((1,-1),repeat=d):
            shifts = {k:sum(a*pick[j] for j,a in row.items()) for k,row in expr.items()}
            if any(abs(x)!=1 for x in shifts.values()):
                continue
            steps = [{j:int(shifts[abs(k)])*(1 if k>0 else -1) for j,k in nb.items()}
                     for nb in tags]
            pos,loops = integrate(steps)
            if all(loop[0][1]%q==0 for loop in loops):
                values = [row.get(0,0)%q for row in pos]
                break
        else:
            return
    if not cyclic(h,q,values):
        raise ArithmeticError('invalid cyclic coordinate')
    return dict(record,values=values)


def choose(q,values):
    """Try every rotation of a largest independent set on the clock."""
    counts = [0]*q
    for x in values:
        counts[x] += 1
    offset = max(range(q),key=lambda a:sum(counts[(a+i)%q] for i in range(0,q-1,2)))
    return offset,{i for i,x in enumerate(values) if (x-offset)%q in range(0,q-1,2)}


def witness(h,parts=None):
    record = discover(h)
    if record:
        return choose(record['modulus'],record['values'])[1]


def translations(h,record):
    """Check a complete coordinate chart and return its verified unit translations."""
    q = record['modulus']
    rows = record['coordinates']
    d = record['dimension']
    n = len(h)
    if (not cyclic(h,q,record['values']) or type(d)!=int or not 1<=d<=n.bit_length()
            or q**d!=n or len(rows)!=n or any(len(row)!=d or any(
                type(x)!=int or not 0<=x<q for x in row) for row in rows)):
        raise ValueError('invalid chart')
    if (record['periods']!=[q]*d or record['signs']!=[1]*d or
            [sum(row)%q for row in rows]!=record['values']):
        raise ValueError('inconsistent coordinate sum')
    index = {tuple(row):i for i,row in enumerate(rows)}
    if len(index)!=n:
        raise ValueError('repeated position')
    moves = []
    for j in range(d):
        perm = []
        for x in rows:
            y = list(x)
            y[j] = (y[j]+1)%q
            perm.append(index[tuple(y)])
        if any(perm[i] not in nb or {perm[k] for k in nb}!=h[perm[i]]
               for i,nb in enumerate(h)):
            raise ValueError('unverified shift')
        moves.append(perm)
    if any(len(nb)!=2*d for nb in h):
        raise ValueError('extra edges in chart')
    return moves


def optimal_sets(h,record):
    """All maximum independent sets for a checked power of an odd cycle."""
    translations(h,record)
    q,d = record['modulus'],record['dimension']
    for tail in product((1,-1),repeat=d-1):
        direction = (1,)+tail
        values = [sum(a*b for a,b in zip(row,direction))%q for row in record['coordinates']]
        for shift in range(q):
            yield direction,shift,frozenset(i for i,x in enumerate(values)
                                            if (x-shift)%q in range(0,q-1,2))
