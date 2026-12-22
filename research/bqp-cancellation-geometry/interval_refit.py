"""Refit projection paths with rigorous bounds on unqueried diagonal entries."""
from fractions import Fraction as F
from bqp_experiment_v5 import BudgetExceeded, normalize
from influence_space import compile_actions, dot, inverse, mv, root, verdict
from gate_scores import Scalars, select
from projection_rounds import fit_path
from path_selection import interval


def solve_range(A,b):
    """Solve A x=b on the range of a positive semidefinite matrix. Free entries zero."""
    n = len(b)
    mat = [[F(x) for x in row]+[F(t)] for row,t in zip(A,b)]
    for i in range(n):
        pivot = mat[i][i]
        if not pivot:
            if mat[i][-1] or any(mat[i][i:]):
                raise ArithmeticError("invalid PSD range")
            continue
        if pivot<0:
            raise ArithmeticError("negative pivot")
        mat[i] = [x/pivot for x in mat[i]]
        for j in range(n):
            if j!=i and mat[j][i]:
                a = mat[j][i]
                mat[j] = [x-a*y for x,y in zip(mat[j],mat[i])]
    return [row[-1] for row in mat]


def sub(A,B):
    return [[a-b for a,b in zip(r,s)] for r,s in zip(A,B)]


def bounds(G,A,h):
    """G includes the new column, A and h are the old block and mixed entries."""
    q = [a-b for a,b in zip(G[-1],h)]
    lo = dot(h,solve_range(A,h))
    hi = G[-1][-1]-dot(q,solve_range(sub(G,A),q))
    if lo>hi:
        raise ArithmeticError("empty diagonal range")
    return lo,hi


def enlarge(A,h,t):
    return [row+[x] for row,x in zip(A,h)]+[list(h)+[t]]


def certify(G,rows,ids):
    """Upper path objective. On fixed paths only the last coordinate is uncertain."""
    upper = [enlarge(A,h,hi) for A,h,lo,hi in rows]
    widths = [hi-lo for A,h,lo,hi in rows]
    fit = fit_path(G,[upper[i] for i in ids],penalties=[widths[i] for i in ids])
    m = len(ids)
    impact = [F(0)]*len(rows)
    miss = [F(0)]*len(rows)
    drift = [F(0)]*len(rows)
    for op,a,b in zip(ids,fit['path'],fit['path'][1:]):
        miss[op] += b[-1]**2
        drift[op] += m*(b[-1]-a[-1])**2
    for i,d in enumerate(widths):
        impact[i] = d*max(miss[i],drift[i])
    # Charge a shared unknown only once across all occurrences and both terms.
    saving = sum(d*min(a,b) for d,a,b in zip(widths,miss,drift))
    bound = fit['objective']-saving
    fit['error'] = min(fit['error'], root(2*bound), (1+18*bound)/6)
    return fit,impact


def shorter(reader,G,H,choice,limit=1):
    """Try a cheaper one-parent recipe. Require exact collinearity modulo W."""
    a,weights = choice['op'],choice['weights']
    inv = inverse(G)
    p = mv(H[a],weights)
    q = mv(inv,p)
    d2 = dot(weights,p)-dot(p,q)
    r = len(G)
    costs = [0]
    for op,c in reader.recipes[1:]:
        costs.append(1+len(reader.ops[op][0])+sum(costs[j] for j,w in enumerate(c) if w))
    def price(op,c):
        return 1+len(reader.ops[op][0])+sum(costs[j] for j,w in enumerate(c) if w)
    candidates = []
    for i,A in enumerate(H):
        for j,h in enumerate(A):
            size = A[j][j]-dot(h,mv(inv,h))
            if size>0:
                candidates.append((1+len(reader.ops[i][0])+costs[j],i,j,size))
    for cost,i,j,size in sorted(candidates)[:limit]:
        if cost>=price(a,weights):
            break
        try:
            value = sum(t*reader.read(j,(i,a),k) for k,t in enumerate(weights) if t)
        except BudgetExceeded:
            break
        if (value-dot(H[i][j],q))**2==size*d2:
            return i,tuple(F(k==j) for k in range(r)),j
    return a,weights,choice['word']


def solve(circuit,output=0,*,rank_cap=8,width_cap=14,work_cap=5000000,
          cheap=True,early=True):
    if any(type(t)!=int or t<1 for t in (rank_cap,width_cap,work_cap)):
        raise ValueError("positive caps required")
    mode,flip,_,_,ops,ids = compile_actions(normalize(circuit,output,0),output)
    out = dict(lower=F(0),upper=F(1),label='UNRESOLVED',rank=0,history=[],
               reason='rank cap',queries=0,work=0,peak=0,forced=0,skipped=0,
               blocked=0,choices=[],refinements=[])
    if mode!='masked':
        return dict(out,reason='requires projection chain')
    m = len(ids)
    if not m:
        return dict(out,reason='constant',lower=F(flip),upper=F(flip),label=verdict(flip,flip))
    reader = Scalars(ops,width_cap,work_cap)
    out.update(actions=m,unique=len(ops))
    G,H = [],[[] for _ in ops]
    try:
        for k in range(rank_cap):
            if k:
                last,c = reader.recipes[k]
                cross = mv(H[last],c)
                G = enlarge(G,cross,dot(c,cross))
            else:
                G = [[F(1)]]
            rows = []
            for op,A in enumerate(H):
                if k and op==last:
                    rows.append((A,cross,G[-1][-1],G[-1][-1]))
                    continue
                h = []
                for j in range(k):
                    if A[j][j]==G[j][j]:
                        h.append(cross[j])
                        out['forced'] += 1
                    elif not A[j][j]:
                        h.append(F(0))
                        out['forced'] += 1
                    else:
                        h.append(reader.read(k,(op,),j))
                lo,hi = bounds(G,A,h)
                rows.append((A,h,lo,hi))
                out['forced'] += lo==hi
            blocked = set()
            while True:
                fit,impact = certify(G,rows,ids)
                if k and fit['objective']>threshold:
                    raise ArithmeticError('no certified drop')
                a,b = interval(fit,m)
                if flip:
                    a,b = -b,-a
                lo,hi = max(out['lower'],(1-b)/2),min(out['upper'],(1-a)/2)
                if lo>hi:
                    raise ArithmeticError("inconsistent intervals")
                unknown = [i for i,(_,_,l,u) in enumerate(rows) if l<u]
                out.update(rank=k+1,lower=lo,upper=hi,label=verdict(lo,hi),skipped=len(unknown))
                out['history'].append(dict(rank=k+1,lower=lo,upper=hi,queries=reader.queries,
                                           unknown=len(unknown),upper_cost=fit['objective']))
                if not fit['objective'] or (early and out['label']!='UNRESOLVED'):
                    out['reason'] = 'exact path' if not fit['objective'] else 'promise'
                    break
                if not unknown:
                    break
                available = [i for i in unknown if i not in blocked]
                if not available:
                    raise BudgetExceeded('unresolved diagonal budget')
                j = max(available,key=lambda i:impact[i])
                A,h,l,u = rows[j]
                try:
                    value = reader.read(k,(j,),k)
                except BudgetExceeded:
                    out['blocked'] += 1
                    blocked.add(j)
                    continue
                if not l<=value<=u:
                    raise ArithmeticError("diagonal outside proved range")
                rows[j] = (A,h,value,value)
                out['refinements'].append((k+1,j))
            if out['reason']!='rank cap' or k+1==rank_cap:
                break
            H = [enlarge(A,h,l) for A,h,l,u in rows]
            choice = select(G,H,ids,fit)
            op,w,word = (shorter(reader,G,H,choice) if cheap else
                         (choice['op'],choice['weights'],choice['word']))
            out['choices'].append((op,word))
            threshold = fit['objective']-choice['drop']
            reader.recipes.append((op,w))
    except BudgetExceeded as exc:
        out['reason'] = str(exc)
    out.update(queries=reader.queries,work=reader.work,peak=reader.peak)
    return out


def coarse_step(miss,drift,terminal=None):
    """Choose a certified local update using rational intervals only.

    For each i supply enclosures of ||Q_i z_i||^2 and ||P_i(z_i-z_{i-1})||^2.
    An optional terminal interval encloses <v,z_m> before the output flip.
    A move at one-based step i means subtract eta*(Q_i z_i + m P_i(z_i-z_{i-1})).
    """
    m = len(miss)
    if not m or len(drift)!=m:
        raise ValueError('two nonempty lists of equal length required')
    M = [(F(a),F(b)) for a,b in miss]
    D = [(F(a),F(b)) for a,b in drift]
    if any(a<0 or a>b for a,b in M+D):
        raise ValueError('invalid squared norm interval')
    J = sum(b for a,b in M)+m*sum(b for a,b in D)
    out = dict(kind='refine',upper_cost=J)
    if terminal is not None:
        t,u = map(F,terminal)
        if t>u:
            raise ValueError('invalid terminal interval')
        rad = min(root(2*J),F(1,4)+4*(J-F(1,32)))
        lo,hi = max(F(0),(1-u-rad)/2),min(F(1),(1-t+rad)/2)
        if lo>hi:
            raise ArithmeticError('inconsistent terminal certificate')
        out.update(lower=lo,upper=hi,label=verdict(lo,hi))
        if out['label']!='UNRESOLVED':
            return dict(out,kind='decision')
    if J<=F(1,32):
        return dict(out,kind='readout')
    best = F(0)
    for i,((a,b),(c,d)) in enumerate(zip(M,D)):
        margin = a+m*m*(c-(D[i+1][1] if i+1<m else 0))
        bound = b+m*m*d
        if margin>0 and margin*margin>best*bound:
            best = margin*margin/bound
            eta = F(1)
            while 4*m*bound*eta>margin:
                eta /= 2
            drop = eta*margin-2*m*eta*eta*bound
            out.update(kind='move',step=i+1,eta=eta,drop=drop)
    return out
