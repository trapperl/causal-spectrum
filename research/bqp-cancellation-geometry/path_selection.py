"""Select directions by certified decrease of the projection path defect.

Exact rational arithmetic. Explicit computational coordinates are searched
by prefix mass. Optional one-projection extensions compete with them.
"""
from fractions import Fraction as F
from functools import cache
from heapq import heappop, heappush

from bqp_experiment_v5 import BudgetExceeded, normalize
from influence_space import Reader, compile_actions, dot, inverse, mv, root, verdict
from projection_rounds import fit_path


def interval(ans, m):
    """Sign interval from terminal evaluation, before complementing."""
    t, j, rho = ans['center'], ans['objective'], ans['response']
    c = 1-F(1,m)
    den = 1+c*j
    radius = root(j*((1+c-rho)*den-c*t*t))/den
    # Tangent to sqrt(2*j) at 1/18 preserves strict exclusion at any precision.
    error = min(ans['error'], (1+18*j)/6)
    return max(t-error, t/den-radius), min(t+error, t/den+radius)


def gradients(path, basis, images, ids):
    """Each half-gradient is a list of scaled diagram roots, never their DD sum."""
    m = len(ids)
    rows = []
    for i, op in enumerate(ids, 1):
        z = path[i]
        terms = list(zip(z, basis))
        terms += [((m-1)*a-m*b, x)
                  for a,b,x in zip(z, path[i-1], images[op])]
        if i < m:
            terms += [(m*(a-b), x) for a,b,x in zip(z, path[i+1], images[ids[i]])]
        row = {}
        for a, ((w,node),q) in terms:
            if a and w:
                row[node] = row.get(node,F(0)) + a*w/(1<<q)
        rows.append({i:a for i,a in row.items() if a})
    return rows


def mass(reader, rows, depth):
    """Sum of squared scores below one prefix using suffix pair contractions."""
    total = F(0)
    for row in rows:
        for i,a in row.items():
            for j,b in row.items():
                if i <= j:
                    total += (1 if i==j else 2)*a*b*reader.inner(i,j,depth)
    return total / (1<<reader.sides)


def child(d, rows, depth, bit):
    out = []
    for row in rows:
        dest = {}
        for i,a in row.items():
            w,j = d.split((1,i),depth)[bit]
            if w:
                dest[j] = dest.get(j,F(0))+a*w
        out.append({i:a for i,a in dest.items() if a})
    return out


def score_extension(reader, rows, vec, outside2):
    """Normalize by the length outside the old span. Gradients vanish inside."""
    (w,idx),q = vec
    return sum((sum((a*reader.inner(i,idx,0) for i,a in row.items()),F(0))
                *w/(1<<(q+reader.sides)))**2 for row in rows) / outside2


def coordinate(d, label):
    edge = d.one
    for i in reversed(range(d.n)):
        edge = d.mk(i,d.zero,edge) if label[i] else d.mk(i,edge,d.zero)
    return edge,0


def choose(reader, rows, G, H, images, stats, cap, extensions):
    d = reader.d
    total = mass(reader,rows,0)
    if total <= 0:
        raise ArithmeticError('no descent at positive defect')
    best, choice = F(0), None
    if extensions:
        inv = inverse(G)
        for op,A in enumerate(H):
            for j,col in enumerate(A):
                outside2 = A[j][j]-dot(col,mv(inv,col))
                if outside2 > 0:
                    val = score_extension(reader,rows,images[op][j],outside2)
                    if val > best:
                        best, choice = val, ('extension',op,j)
    # A suffix peak can be much tighter than its total mass for a flat vector.
    @cache
    def peak(i):
        if i==0:
            return 1
        reader.tick()
        _,a,b = d.nodes[i]
        return max(abs(w)*peak(j) for w,j in (a,b) if w)

    def bound(sub, energy):
        value = sum((sum((abs(a)*peak(i) for i,a in row.items()),F(0))**2
                     for row in sub),F(0))
        return min(energy,value/(1<<reader.sides))

    # Higher bound first, then deeper prefixes on ties. A leaf bound is exact.
    heap = [(-bound(rows,total),0,(),total,rows)]
    while heap and -heap[0][0] > best:
        neg,_,label,energy,sub = heappop(heap)
        q = len(label)
        if q == d.n:
            best, choice = -neg, ('coordinate',label)
            break
        if stats['splits'] >= cap:
            stats['coordinate_upper'] = -neg
            raise BudgetExceeded('prefix cap')
        stats['splits'] += 1
        left = child(d, sub, q, 0)
        val = mass(reader,left,q+1)
        if not 0 <= val <= energy:
            raise ArithmeticError('invalid prefix mass')
        for bit, amount in enumerate((val,energy-val)):
            if amount <= best:
                continue
            nxt = child(d,sub,q,1) if bit else left
            upper = bound(nxt,amount)
            if upper > best:
                heappush(heap,(-upper,-q-1,label+(bit,),amount,nxt))
    peak.cache_clear()
    if choice[0]=='coordinate':
        vec = coordinate(d,choice[1])
    else:
        vec = images[choice[1]][choice[2]]
    return vec, choice, best, total


def support_floor(j, upper, m):
    """Lower bound on union support of ANY path with objective <= 1/36."""
    if j <= F(1,36):
        return 0
    q = (j-F(1,36))**2/(8*m*upper)
    return -(-q.numerator//q.denominator)


def solve(circuit, output=0, *, rank_cap=8, node_cap=100000,
          work_cap=2000000, prefix_cap=10000, extensions=True, early=True):
    """A label uses the promise. Every completed interval is unconditional."""
    caps = (rank_cap,node_cap,work_cap,prefix_cap)
    if any(type(x)!=int or x<1 for x in caps):
        raise ValueError("positive integer caps required")
    mode,flip,nd,ns,ops,ids = compile_actions(normalize(circuit,output,0),output)
    out = dict(lower=F(0),upper=F(1),label='UNRESOLVED',rank=0,
               splits=0,history=[],probes=0,wires=nd+ns)
    if mode != 'masked':
        return dict(out,reason='requires projection chain')
    m = len(ids)
    if not m:
        return dict(out,reason='constant',lower=F(flip),upper=F(flip),label=verdict(flip,flip))
    out.update(actions=m,unique=len(ops),reason='rank cap')
    reader = None
    try:
        reader = Reader(nd,ns,ops,node_cap,work_cap)
        basis = [reader.initial]
        images = [[] for _ in ops]
        G, H = [], [[] for _ in ops]
        for rank in range(1,rank_cap+1):
            x = basis[-1]
            for op,columns in enumerate(images):
                columns.append(reader.act(op,x))
            for A,u in [(G,x)]+[(A,cols[-1]) for A,cols in zip(H,images)]:
                row = [reader.gram(b,u) for b in basis]
                for old,a in zip(A,row):
                    old.append(a)
                A.append(row)
            fit = fit_path(G,[H[i] for i in ids])
            j = fit['objective']
            if out['history']:
                prev = out['history'][-1]
                if j > prev['objective']-prev['score']/(1+4*m):
                    raise ArithmeticError('insufficient progress')
            a,b = interval(fit,m)
            if flip:
                a,b = -b,-a
            lo,hi = max(out['lower'],(1-b)/2),min(out['upper'],(1-a)/2)
            if lo > hi:
                raise ArithmeticError('contradictory certificates')
            out.update(lower=lo,upper=hi,label=verdict(lo,hi),rank=rank)
            entry = dict(objective=j,lower=lo,upper=hi,center=fit['center'],
                         response=fit['response'],old_error=fit['error'])
            out['history'].append(entry)
            if not j or (early and out['label'] != 'UNRESOLVED'):
                out['reason'] = 'exact path' if not j else 'promise'
                break
            if rank == rank_cap:
                break
            rows = gradients(fit['path'],basis,images,ids)
            vec,choice,best,total = choose(reader,rows,G,H,images,out,prefix_cap,extensions)
            entry.update(choice=choice,score=best,mass=total,
                         support_floor=support_floor(j,best,m))
            basis.append(vec)
    except BudgetExceeded as exc:
        out['reason'] = str(exc)
    except RecursionError:
        out['reason'] = 'recursion cap'
    if 'coordinate_upper' in out:
        out['support_floor'] = support_floor(out['history'][-1]['objective'],
                                             out['coordinate_upper'],m)
    if reader:
        out.update(nodes=len(reader.d.nodes),probes=reader.probes,work=reader.d.work)
    return out
