"""Run python projection_rounds_checks.py in the research directory."""
from fractions import Fraction as F
import gc
from bqp_experiment_v5 import reference
from influence_space import Reader, compile_actions, dot, fit, inverse, mv
from influence_space_checks import masked_panel
from joint_turns_checks import hidden_turns, boundary
from projection_rounds import parameters, radius, solve, fit_path


def panel():
    count = promised = completed = multiple = 0
    stops = {}
    for g, o in masked_panel():
        p = reference(g, o)[0]
        r = solve(g, o, early=False)
        count += 1
        multiple += r['sides'] > 0
        assert r['lower'] <= p <= r['upper']
        for k, data in enumerate(r['history'], 1):
            diff = abs(1-2*p-data['center'])
            a = r['actions'] + r['h']**2
            assert diff <= data['error']
            assert diff**2*(2*r['h']*k)**2 <= a*data['norm2']
        if abs(1-2*p) >= F(1, 3):
            promised += 1
            assert r['label'] == ('YES' if p > F(1, 2) else 'NO')
        completed += r['rounds'] == r['sufficient']
        if r['rounds'] != r['sufficient']:
            stops[r['reason']] = stops.get(r['reason'],0)+1
        if count % 25 == 0:
            gc.collect()
    print("Native panel, total / with selectors / completed full count / promised and correct",
          count, multiple, completed, promised)
    print("Early resource stops",stops)
    assert (count, promised) == (700, 226)


def coordinates(g, o):
    """Optional small-case cross-check. Construct an invariant span by brute force."""
    mode, flip, nd, ns, ops, ids = compile_actions(g, o)
    assert mode == 'masked' and not flip
    reader = Reader(nd, ns, ops, 350000, 6000000)
    basis = [reader.initial]
    images = [[] for _ in ops]
    while True:
        G = [[reader.gram(x,y) for y in basis] for x in basis]
        inv = inverse(G)
        extra = None
        models = []
        for op, columns in enumerate(images):
            columns.append(reader.act(op, basis[-1]))
            H = [[reader.gram(x,y) for y in columns] for x in basis]
            A = fit(inv, H)
            for i, c in enumerate(zip(*A)):
                if extra is None and H[i][i] > dot(H[i], c):
                    extra = columns[i]
            models.append(A)
        if extra is None:
            return G, [models[i] for i in ids]
        assert len(basis) < 8
        basis.append(extra)


def small_rounds(G, ops, p):
    m = len(ops)
    h, limit = parameters(m)
    zero = [F(0)]*len(G)
    v = [F(1)]+zero[1:]
    y = [zero]*m
    x = v
    for A in ops:
        x = mv(A, x)
    s = 1-2*p
    assert dot(G[0], x) == s
    total = energy = F(0)
    first = None
    records = []
    for k in range(1, limit+1):
        z = v
        out = []
        for yi, A in zip(y, ops):
            z = [(a+h*b)/(1+h) for a,b in zip(yi,z)]
            arg = [2*a-b for a,b in zip(z,yi)]
            out.append([2*a-b for a,b in zip(mv(A,arg),arg)])
        y = out
        total += dot(G[0],z)
        diff = [a-b for a,b in zip(z,x)]
        energy += dot(diff,mv(G,diff))
        assert 2*h*energy <= m+h*h
        norm2 = sum(dot(u,mv(G,u)) for u in y)
        err = radius(m,h,k,norm2)
        assert abs(total/k-s) <= err
        records.append(dict(center=total/k,error=err,norm2=norm2))
        if first is None and abs(total/k)+F(1,3)>err:
            first = k
            assert s*total > 0
    assert first and records[-1]['error'] < F(1,3)
    return first, records


def verify_fit(G,ops,p):
    H = [[[dot(row,col) for col in zip(*A)] for row in G] for A in ops]
    m = len(H)
    s = 1-2*p
    last = None
    ranks = []
    for r in range(1,len(G)+1):
        g = [row[:r] for row in G[:r]]
        hs = [[row[:r] for row in A[:r]] for A in H]
        ans = fit_path(g,hs)
        assert abs(s-ans['center']) <= ans['error']
        assert last is None or ans['objective'] <= last
        last = ans['objective']
        path = ans['path']
        for i in range(1,m+1):
            for j in range(r):
                c = path[i]
                derivative = dot(g[j],c)-dot(hs[i-1][j],c)
                for t in (i-1,i+1):
                    if t <= m:
                        derivative += m*dot(hs[min(i,t)][j],[a-b for a,b in zip(c,path[t])])
                assert derivative == 0
        if ans['error'] < abs(ans['center'])+F(1,3):
            ranks.append(r)
            assert ans['center']*s > 0
    assert last == 0
    print("Minimum defect, first deciding prefix rank",min(ranks),"of",len(G))


def hidden():
    for on,p in [(False,F(110881,524288)),(True,F(50059024049604593,72057594037927936))]:
        g,o = hidden_turns(on)
        r = solve(g,o)
        G,ops = coordinates(g,o)
        verify_fit(G,ops,p)
        first, records = small_rounds(G,ops,p)
        assert r['history'] == records[:r['rounds']]
        print("22 tests", "YES" if on else "NO", "direct diagram rounds", r['rounds'],
              r['reason'], "invariant rank", len(G), "first certified round", first,
              "sufficient",len(records))
        gc.collect()


def limits():
    g,o,_ = boundary()
    r = solve(g,o,rounds=1)
    assert r['rounds'] == 1 and r['label'] == 'UNRESOLVED'
    short = solve(g,o,work_cap=r['work']+1)
    assert short['history'] == r['history'] and short['reason'] == 'work cap'
    assert solve(g,o,node_cap=2)['label'] == 'UNRESOLVED'
    assert solve([('H',0)])['reason'] == 'requires projection chain'
    assert solve([('X',0)])['lower'] == 1 and solve([])['upper'] == 0
    print("Short run, caps, unsupported mode and constants checked")


def weighted_family(n):
    """One zero-line test with n-1+i plus-line tests, using clean scratch."""
    scratch = 2*n
    out = 4*n
    g = []
    for i in range(1,n+1):
        plus = [q for q in range(n+i) if q != i-1]
        wires = [i-1]+plus
        prep = [('H',q) for q in plus]+[('X',q) for q in wires]
        flag = wires[0]
        for j,q in enumerate(wires[1:]):
            prep.append(('CCX',flag,q,scratch+j))
            flag = scratch+j
        y = out+i
        g += prep+[('H',y),('CCX',y,flag,out)]+prep[::-1]
    return g,out


def check_width():
    for n in (4,8,12):
        mode, flip, nd, ns, ops, ids = compile_actions(*weighted_family(n))
        assert mode == 'masked' and not flip and not ns and len(ids)==n
        refs = [(frame, ('Z',test[1]),side,bit) for frame,test,side,bit in ops]
        reader = Reader(nd, ns, refs, 200000, 3000000)
        d = reader.d
        v = reader.initial
        # Rescale z_m on round two by (1+h)/(h/(1+h))^m and 2^(2n-1).
        h,_ = parameters(n)
        scale = 2*n-1
        def slice_zero(e):
            for q in range(n,nd):
                e = d.restrict(e,q,0)
            return e
        e = d.scale(slice_zero(v[0]), (1+h)<<scale)
        for op in ids:
            w,q = reader.act(op,v)
            e = d.add(e,d.scale(slice_zero(w),2 << (scale-q)))
        nodes = set()
        for x in range(1,1<<(n//2)):
            residual = e
            for q in range(n//2):
                residual = d.restrict(residual,q,(x>>q)&1)
            nodes.add(residual[1])
            for b in (0,1):
                leaf = residual
                for q in range(n//2,n):
                    leaf = d.restrict(leaf,q,b)
                expected = -4*sum(1<<(n-i-1) for i in range(n)
                                  if not ((x>>i)&1 if i<n//2 else b))
                assert leaf == (expected,0)
        assert len(nodes) == (1<<(n//2))-1
        H = [[[1-F(1,1<<(n-1+i))]] for i in range(1,n+1)]
        ans = fit_path([[1]],H)
        assert ans['center']-ans['error'] > -F(1,3)
        print("Second round, data bits / distinct residual nodes / rank-one exclusion of YES",
              n,len(nodes),True)
        gc.collect()


def long_chain():
    # Floating point sanity check only. Complex numbers encode real plane vectors.
    from cmath import exp
    from math import cos, pi, sqrt
    m = 4096
    h,limit = parameters(m)
    s = -cos(pi/m)**m
    phases = [exp(2j*pi*i/m) for i in range(1,m+1)]
    y = [0j]*m
    total = 0.0
    first = None
    for k in range(1,limit+1):
        z = 1+0j
        for i,phase in enumerate(phases):
            z = (y[i]+h*z)/(1+h)
            y[i] = phase*(2*z-y[i]).conjugate()
        total += z.real
        err = sqrt((m+h*h)*sum(abs(t)**2 for t in y))/(2*h*k)
        assert abs(total/k-s) <= err+1e-11
        if first is None and total/k+err < 1/3:
            first = k
    assert first is not None and abs(total/limit-s)<1/3
    print("Rotating lines (float), tests / first exclusion of NO / sufficient / mean / true sign",
          m,first,limit,round(total/limit,6),round(s,6))


if __name__ == '__main__':
    limits()
    long_chain()
    check_width()
    hidden()
    panel()
