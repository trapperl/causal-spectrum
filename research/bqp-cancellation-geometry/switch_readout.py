"""Exact two-way switching for the full backward observable on real circuits.
A stores a diagonal cubic sign. B stores a vectorized operator of bounded nullity.
Dependencies: backward_relations.py and bqp_experiment_v5.py.
"""
from collections import deque
from fractions import Fraction
from backward_relations import Relation, pull, bits, frame_sign
from bqp_experiment_v5 import normalize, parity, substitute


def pivots(rows):
    p = {}
    for r in rows:
        while r:
            i = r.bit_length()-1
            if i not in p:
                p[i] = r
                break
            r ^= p[i]
    return p


def kernel(rows,n):
    p = pivots(rows)
    out = []
    for i in range(n):
        if i not in p:
            a = 1 << i
            for j in sorted(p):
                a |= parity(p[j] & a) << j
            out.append(a)
    return out


def basis_and_dual(directions,n):
    """Keep an independent subset, and use standard coordinates as complement."""
    piv,chosen = {},[]
    for i,r in enumerate(directions):
        while r:
            j = r.bit_length()-1
            if j not in piv:
                piv[j] = r
                chosen.append(i)
                break
            r ^= piv[j]
    axes = [1<<j for j in range(n) if j not in piv] + [directions[i] for i in chosen]
    rows = [sum(((b >> i)&1)<<j for j,b in enumerate(axes)) for i in range(n)]
    dual = [1<<i for i in range(n)]
    ops = []
    def add(i,j):
        rows[j] ^= rows[i]
        dual[j] ^= dual[i]
        ops.append(('CX',i,j))
    for i in range(n):
        if not (rows[i] >> i & 1):
            j = next(j for j in range(i+1,n) if rows[j] >> i & 1)
            add(j,i)
        for j in range(n):
            if j != i and rows[j] >> i & 1:
                add(i,j)
    assert rows == [1<<i for i in range(n)]
    return axes,dual,ops[::-1],chosen


def change(poly,forms):
    """Simultaneous substitution of linear forms into multilinear ANF."""
    ans = set()
    for mask in poly:
        terms = {0}
        for i in bits(mask):
            new = set()
            for j in bits(forms[i]):
                # Toggle separately since OR may identify two terms.
                for t in terms:
                    new.symmetric_difference_update([t | (1<<j)])
            terms = new
        ans ^= terms
    return ans


def radical(poly,n):
    # For a cubic, the quadratic coefficient ij in its derivative along s
    # is the sum of s_l over cubic terms {i,j,l}.
    constraints = {}
    for m in poly:
        if m.bit_count()==3:
            for l in bits(m):
                pair = m ^ (1<<l)
                constraints[pair] = constraints.get(pair,0) ^ (1<<l)
    return kernel(constraints.values(),n)


def from_cubic(poly,n,limit):
    directions = radical(poly,n)
    k = n-len(directions)
    if k>limit:
        return None
    axes,_,linear,_ = basis_and_dual(directions,n)
    forms = [sum(((a>>i)&1)<<j for j,a in enumerate(axes)) for i in range(n)]
    new = change(poly,forms)
    cubic = [m for m in new if m.bit_count()==3]
    assert all(m < (1<<k) for m in cubic)
    r = Relation(n,0)
    r.v = {x: (-1)**(int(0 in new)+sum((x&m)==m for m in cubic)) for x in range(1<<k)}
    r.exponent = -(n-k)
    r.peak = len(r.v)
    r.frame = deque(('H',i) for i in range(k,n))
    for m in sorted(new):
        if 1<=m.bit_count()<=2:
            r.frame.append(('Z' if m.bit_count()==1 else 'CZ', *bits(m)))
    r.frame.extend(linear)
    r.frame.extend(('CX',i,i+n) for i in range(n))
    r.compress()
    assert nullity(r)==k
    return r


def nullity(r):
    a = next(iter(r.v))
    return len(pivots(x^a for x in r.v))


def entry(r,n,x):
    """Exact diagonal entry. Project to one label and recover Clifford sign."""
    t = Relation(n,0)
    t.v,t.frame,t.exponent = dict(r.v),deque(r.frame),r.exponent
    label = x | (x<<n)
    for j in range(2*n):
        t.project((0,1<<j,-1 if label>>j & 1 else 1),0)
        if not t.v:
            return Fraction(0)
    t.frame.extend(('X',j) for j in bits(label))
    assert len(t.v)==1 and t.exponent%2==0
    b,a = next(iter(t.v.items()))
    return a*frame_sign(t.frame,2*n,b)*Fraction(2)**(-t.exponent//2)


def to_cubic(r,n):
    """Recover the exact diagonal sign or prove that it is outside A."""
    for i in range(n):
        x,z,s = pull(r.frame,0,(1<<i)|(1<<(n+i)),1)
        if x or any(s != (-1)**parity(z & b) for b in r.v):
            return None
    anchor = next(iter(r.v))
    generators = kernel([b^anchor for b in r.v],2*n)
    shifts = []
    for z in generators:
        x,y,s = pull(list(reversed(r.frame)),0,z,(-1)**parity(z & anchor))
        assert (x>>n)==(x & ((1<<n)-1))
        low = (y & ((1<<n)-1)) ^ (y>>n)
        shifts.append((x>>n,low,int(s<0)))
    axes,dual,_,chosen = basis_and_dual([a for a,_,_ in shifts],n)
    k = n-len(chosen)
    assert k == nullity(r)
    vals = []
    for mask in range(1<<k):
        point = sum(axes[i] for i in bits(mask))  # complement is standard
        sign = entry(r,n,point)
        assert abs(sign)==1
        vals.append(int(sign<0))
    for i in range(k):
        for mask in range(1<<k):
            if mask >> i & 1:
                vals[mask] ^= vals[mask^(1<<i)]
    poly = {i for i,c in enumerate(vals) if c}
    if any(m.bit_count()>3 for m in poly):
        return None
    for j,idx in enumerate(chosen,k):
        _,z,b = shifts[idx]
        if b:
            poly.add(1<<j)
        for i in range(j):
            if parity(z & axes[i]):
                poly.add((1<<j)|(1<<i))
    return change(poly,dual)


def advance_frame(r,g,n):
    for offset in (0,n):
        qs = [q+offset for q in g[1:]]
        if g[0]=='CCX':
            r.toffoli(*qs)
        else:
            r.frame.append((g[0],*qs))


def evaluate(circuit,output,k=3):
    """All-zero input. Return exact acceptance or None, plus the cut diagnostics."""
    if type(k)!=int or k<0:
        raise ValueError('nonnegative integer nullity bound required')
    gates = normalize(circuit,output,0)
    pos = {x:i for i,x in enumerate(sorted({output}|{q for g in gates for q in g[1:]}))}
    n = len(pos)
    gates = [(op,*(pos[q] for q in qs)) for op,*qs in gates]
    p = {1<<pos[output]}
    r = None
    stats = dict(A_to_B=0,B_to_A=0,peak_terms=1,peak_frame_entries=0,failed_cut=None)
    for i in range(len(gates)-1,-1,-1):
        g = gates[i]
        t = 1<<g[-1]
        if r is None:
            if g[0]=='H':
                if all(not m&t for m in p):
                    continue
            else:
                h = substitute(p,t,{t,sum(1<<q for q in g[1:-1])})
                if all(m.bit_count()<=3 for m in h):
                    p = h
                    stats['peak_terms'] = max(stats['peak_terms'],len(p))
                    continue
            # H leaves nullity invariant. A doubled Toffoli changes it by <=6.
            r = from_cubic(p,n,k+(6 if g[0]=='CCX' else 0))
            if r is None:
                stats['failed_cut']=i
                return None,stats
            stats['A_to_B'] += 1
        advance_frame(r,g,n)
        stats['peak_frame_entries'] = max(stats['peak_frame_entries'],r.peak)
        if nullity(r)>k:
            p = to_cubic(r,n)
            if p is None:
                stats['failed_cut']=i
                return None,stats
            stats['B_to_A'] += 1
            stats['peak_terms'] = max(stats['peak_terms'],len(p))
            r = None
    mean = entry(r,n,0) if r is not None else Fraction((-1)**int(0 in p))
    return (1-mean)/2,stats


def phase_decomposition(circuit, output, block_limit=6):
    """Return the exact small-block sign and unevaluated large diagonal factors.
    None for the sign means the decomposition was not recognized.
    """
    from collections import defaultdict
    gates = normalize(circuit,output,0)
    sites = sorted({output}|{q for g in gates for q in g[1:]})
    pos = {q:i for i,q in enumerate(sites)}
    gates = [(op,*(pos[q] for q in qs)) for op,*qs in gates]
    mask = 1<<pos[output]
    global_sign = 1
    while gates and gates[-1][0] in ('CX','X'):
        g = gates.pop()
        if mask>>g[-1]&1:
            if g[0]=='X':
                global_sign *= -1
            else:
                mask ^= 1<<g[1]
    last = {q:i for i,g in enumerate(gates) for q in g[1:]}
    if any(q not in last or gates[last[q]]!=('H',q) for q in bits(mask)):
        return None,(),()
    remove = {last[q] for q in bits(mask)}
    gates = [g for i,g in enumerate(gates) if i not in remove]
    kept, protected = [],set()
    z = i = 0
    while i < len(gates):
        g = gates[i]
        t = g[-1]
        j = i+1
        if g[0]=='H':
            while j<len(gates) and gates[j][0]=='CX' and gates[j][-1]==t:
                j+=1
            if (j>i+1 and j<len(gates) and gates[j]==g and
                    any((mask>>q)&1 for e in gates[i+1:j] for q in e[1:])):
                for _,a,b in gates[i+1:j]:
                    protected.update((a,b))
                    u,v=(mask>>a)&1,(mask>>b)&1
                    z ^= (u<<b) ^ (v<<a)
                    if u and v:
                        global_sign *= -1
                i=j+1
                continue
        if t in protected:
            return None,(),()
        kept.append(g)
        i+=1
    # The removed diagonal phases commute to the end of the remaining gates.
    owner = [{q} for q in range(len(sites))]
    for g in kept:
        joint = set().union(*(owner[q] for q in g[1:]))
        for q in joint:
            owner[q]=joint
    widths, pending = [], []
    mean = Fraction(global_sign)
    for head,block in enumerate(owner):
        if head!=min(block):
            continue
        widths.append(len(block))
        bm = sum(1<<q for q in block)
        dx,dz = bm & mask, bm & z
        if not dx|dz:
            continue
        if len(block)>block_limit:
            if dx:
                return None,(),()
            pending.append(([g for g in kept if g[-1] in block],dz))
            continue
        v = {0:1}
        for op,*qs in kept:
            if qs[-1] not in block:
                continue
            w = defaultdict(int)
            target = 1<<qs[-1]
            controls = sum(1<<q for q in qs[:-1])
            for label,c in v.items():
                if op=='H':
                    w[label & ~target] += c
                    w[label | target] += -c if label & target else c
                else:
                    w[label ^ target if label & controls==controls else label] += c
            v = {l:c for l,c in w.items() if c}
        mean *= Fraction(sum(c*v.get(l^dx,0)*(-1)**parity(l&dz) for l,c in v.items()),
                         sum(c*c for c in v.values()))
    return mean,tuple(widths),tuple(pending)


def phase_components(circuit, output, block_limit=6):
    """Preserve the exact fixed-cap interface."""
    sign,widths,pending = phase_decomposition(circuit,output,block_limit)
    if sign is None or any(w>block_limit for w in widths):
        return None,()
    return (1-sign)/2,widths


def decide(circuit,output,k=3,block_limit=6):
    gates = normalize(circuit,output,0)
    p,stats = evaluate(gates,output,k)
    if p is not None:
        return p,stats
    p,widths = phase_components(gates,output,block_limit)
    stats['component_widths'] = widths
    return p,stats
