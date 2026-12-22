"""One-sided trajectory certificates for the promised spectral gap. Exact arithmetic."""
from fractions import Fraction as Q
from collections import defaultdict
from bqp_experiment_v5 import normalize


def compact(circuit, output):
    gates = normalize(circuit, output, 0)
    wires = sorted({output} | {q for g in gates for q in g[1:]})
    index = {q:i for i,q in enumerate(wires)}
    return [(g[0], *(index[q] for q in g[1:])) for g in gates], index[output]


def images(g, x):
    """Apply the unnormalized gate to one basis label."""
    target = 1 << g[-1]
    if g[0] == 'H':
        return ((x & ~target, 1), (x | target, -1 if x & target else 1))
    ctrls = sum(1 << q for q in g[1:-1])
    return ((x ^ target if x & ctrls == ctrls else x, 1),)


def advance(g, state):
    out = defaultdict(int)
    for x, a in state.items():
        for y, v in images(g, x):
            out[y] += v*a
    return {y:a for y,a in out.items() if a}


def verify(circuit, output, bit, path):
    """Check a proposed trajectory. Keys use compact wire order, increasing by label.
    path[t-1] is the rational vector at cut t, multiplied by sqrt(2**H_count).
    Every omitted coordinate is zero. The initial vector is fixed by the verifier.
    """
    gates, o = compact(circuit,output)
    if bit not in (0,1) or len(path) != len(gates):
        raise ValueError("invalid bit or path length")
    count = 1+max([o]+[q for g in gates for q in g[1:]])
    prev = {0: Q(1)}
    h = 0
    loss = Q(0)
    for g, row in zip(gates,path):
        if any(type(i) is not int or not 0 <= i < 1<<count or
               type(a) not in (int,Q) for i,a in row.items()):
            raise ValueError("expected valid label and rational coefficient")
        h += g[0]=='H'
        wanted = advance(g,prev)
        loss += Q(sum((row.get(i,0)-wanted.get(i,0))**2
                      for i in row.keys() | wanted.keys()), 1<<h)
        prev = row
    terminal = Q(sum(a*a for x,a in prev.items() if (x>>o & 1)!=bit), 1<<h)
    return 4*len(gates)*loss + Q(4,3)*terminal


def solve_positive(A,b):
    """Exact elimination. The restricted Hessian is positive definite."""
    n = len(b)
    for j in range(n):
        assert A[j][j] > 0
        for i in range(j+1,n):
            if not A[i][j]:
                continue
            f = A[i][j]/A[j][j]
            for k in range(j,n):
                A[i][k] -= f*A[j][k]
            b[i] -= f*b[j]
    x = [Q(0)]*n
    for i in reversed(range(n)):
        x[i] = (b[i]-sum(A[i][j]*x[j] for j in range(i+1,n)))/A[i][i]
    return x


def optimize(gates, o, bit, supports):
    """Minimize the score on given coordinate subspaces. Gates already compact."""
    rows = []
    n = 0
    for S in supports:
        rows.append({x:i+n for i,x in enumerate(sorted(S))})
        n += len(S)
    A = [[Q(0)]*n for _ in range(n)]
    b = [Q(0)]*n
    h = 0
    L = len(gates)
    for t,g in enumerate(gates):
        h += g[0]=='H'
        weight = Q(4*L, 1<<h)
        for x,i in rows[t].items():
            A[i][i] += weight
            if t==L-1 and (x>>o & 1)!=bit:
                A[i][i] += Q(4,3*(1<<h))
        source = {0:None} if not t else rows[t-1]
        for x,j in source.items():
            if j is not None:
                A[j][j] += weight*(2 if g[0]=='H' else 1)
            for y,v in images(g,x):
                if y not in rows[t]:
                    continue
                i = rows[t][y]
                if j is None:
                    b[i] += weight*v
                else:
                    A[i][j] -= weight*v
                    A[j][i] -= weight*v
    x = solve_positive(A,b)
    return [{label:x[i] for label,i in row.items()} for row in rows]


def decide(circuit, output=0, cap=8, max_variables=128):
    """Find a certificate within budgets. An inconclusive run returns None."""
    if cap<1 or max_variables<0:
        raise ValueError("bad budget")
    circuit = list(circuit)
    gates, o = compact(circuit,output)
    path = []
    state = {0:1}
    for g in gates:
        new = advance(g,state)
        state = {x:new[x] for x in sorted(new,key=lambda i:(-abs(new[i]),i))[:cap]}
        path.append(state)
    for bit in (0,1):
        score = verify(circuit,output,bit,path)
        if score < Q(1,2):
            return bit,score,path,'trial'
    if sum(map(len,path)) <= max_variables:
        for bit in (0,1):
            opt = optimize(gates,o,bit,path)
            score = verify(circuit,output,bit,opt)
            if score < Q(1,2):
                return bit,score,opt,'optimized'
    return None
