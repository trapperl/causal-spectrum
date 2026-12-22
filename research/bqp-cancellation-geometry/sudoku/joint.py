"""Learn possible label classes from products, then reason about their overlaps."""
from collections import defaultdict
from itertools import combinations
from math import comb

from . import borrow,focus,focus_weights,joint_slices,odd_layers,operations,phases,tight
from .sudoku import bitlist


def indices(mask):
    return (x.bit_length()-1 for x in bitlist(mask))


def groups(g):
    """Every independent set lies in a returned mask, possibly an overestimate."""
    n = len(g)
    allbits = (1<<n)-1
    bad = [sum(1<<i for i in nb) for nb in g]
    candidates = {1<<i for i in range(n)}
    done = set()
    for i in range(n):
        for j in indices(((1<<i)-1)&~bad[i]):
            # x_ic x_jc = 1. Every possible member must survive both exclusions.
            pool = allbits & ~(bad[i]|bad[j])
            if pool in done:
                continue
            done.add(pool)
            hit,x = max(((bad[v]&pool).bit_count(),v) for v in indices(pool))
            if hit:
                # Two cases of the additional product x_ic x_jc x_xc.
                candidates.update((pool^(1<<x),pool&~bad[x]))
            else:
                candidates.add(pool)
    largest = []
    for mask in sorted(candidates,key=lambda u:(-u.bit_count(),u)):
        if all(mask&~m for m in largest):
            largest.append(mask)
    return largest


def cover(g,k,bags):
    """Try a cover by genuine classes only. Check the resulting template."""
    remaining = (1<<len(g))-1
    out = [-1]*len(g)
    for c in range(k):
        best = 0
        for bag in bags:
            b = bag&remaining
            if b.bit_count()<=best.bit_count():
                continue
            if all(j not in g[i] for i,j in combinations(indices(b),2)):
                best = b
        if not best:
            break
        for i in indices(best):
            out[i] = c
        remaining ^= best
        if not remaining:
            phases.verify(g,k,out)
            return out


def incidence(n,bags,cut):
    """A product of unused-group bits indicates a row still requiring coverage."""
    heavy = [b for b in bags if b.bit_count()>cut]
    small = [b for b in bags if b.bit_count()<=cut]
    support = [0]*n
    for j,mask in enumerate(heavy):
        for i in indices(mask):
            support[i] |= 1<<j
    return len(heavy),small,support


def worst(k,model,w):
    """Separate all product-count inequalities by sorting, including zero terms."""
    m,small,support = model
    bykey = defaultdict(int)
    for i,key in enumerate(support):
        bykey[key] += w[i]
    tiers = defaultdict(list)
    for key,cost in bykey.items():
        tiers[key.bit_count()].append((cost,key))
    cap,bag = max(((sum(w[i] for i in indices(b)),b) for b in small),default=(0,0))
    order = {}
    for d,entries in tiers.items():
        entries.sort()
        sums = [0]
        for cost,key in entries:
            sums.append(sums[-1]+cost)
        order[d] = (comb(m,d)-len(entries),sums)
    best = None
    for t in range(max(0,m-k),m+1):
        left = k-m+t
        counts = {d:max(0,comb(t,d)-missing) for d,(missing,sums) in order.items()}
        need = sum(order[d][1][a] for d,a in counts.items())
        if best is None or need-left*cap<best[0]:
            best = need-left*cap,t,counts
    margin,t,counts = best
    chosen = {key for d,a in counts.items() for _,key in tiers[d][:a]}
    normal = [int(s in chosen)-(k-m+t)*((bag>>i)&1) for i,s in enumerate(support)]
    return margin,normal


def learn(n,k,model,steps):
    """Use violated inequalities as integer updates. Weights never go negative."""
    w = [1]*n
    for step in range(steps+1):
        margin,a = worst(k,model,w)
        if margin>0:
            return w
        if max(a)<=0:
            break
        w = [max(0,x+y) for x,y in zip(w,a)]


def missing(n,bags):
    """Necessary conditions on omitted groups. Single occurrences force use."""
    m,_,support = incidence(n,bags,0)
    keep = set(range(m))
    g = [set() for _ in range(m)]
    for s in support:
        if s.bit_count()==1:
            keep.discard(s.bit_length()-1)
        elif s.bit_count()==2:
            i,j = indices(s)
            g[i].add(j)
            g[j].add(i)
    return focus.induced(g,sorted(keep))


def direction(g,t,a):
    """A positive (2t-1)I - 2J + aA rules out an independent set of size t."""
    n = len(g)
    coords = [(i,j) for i in range(n) for j in range(i,n)]
    values = [(2*t-1)*(i==j)-2+a*(j in g[i]) for i,j in coords]
    return focus_weights.witness(n,coords,values)


def multiplier(g,t):
    n = len(g)
    if n<t:
        return 0
    if t<=1 or not any(g):
        return None
    # A failed quadratic test gives a necessary half-line for the edge weight.
    lo,hi = 0,2*n
    while lo<=hi:
        a = (lo+hi)//2
        v = direction(g,t,a)
        if v is None:
            return a
        slope = sum(v[i]*sum(v[j] for j in nb) for i,nb in enumerate(g))
        if not slope:
            return None
        if slope>0:
            lo = a+1
        else:
            hi = a-1


def slices(g):
    for i,nb in enumerate(g):
        yield focus.induced(g,[j for j in range(len(g)) if i!=j and j not in nb])


def exclude(h,t):
    a = multiplier(h,t)
    if a is not None:
        return dict(square=a)
    if t>=2:
        cases = []
        for sub in slices(h):
            a = multiplier(sub,t-1)
            if a is None:
                return None
            cases.append(a)
        return dict(cases=cases)


def linked(h,i,j,d):
    """Can we send d units from i to j with one unit of capacity per edge?"""
    residual = [dict.fromkeys(nb,1) for nb in h]
    for _ in range(d):
        pred = {i:None}
        queue = [i]
        for v in queue:
            for u,c in residual[v].items():
                if c and u not in pred:
                    pred[u] = v
                    queue.append(u)
            if j in pred:
                break
        else:
            return False
        u = j
        while u!=i:
            v = pred[u]
            residual[v][u] -= 1
            residual[u][v] += 1
            u = v
    return True


def pieces(h,split=False):
    # Dropping bridges only relaxes the omitted-group constraints.
    loose = [set(nb) for nb in h]
    for block in focus.blocks(h):
        if len(block)==2:
            i,j = block
            loose[i].remove(j)
            loose[j].remove(i)
    parts = sorted(focus.pieces(loose,range(len(h))))
    if not split:
        return parts
    result = []
    for part in parts:
        sub = focus.induced(h,part)
        d = min(map(len,sub))
        left = list(range(len(part)))
        while left:
            i = left[0]
            peers = [i]+[j for j in left[1:] if linked(sub,i,j,d)]
            result.append([part[j] for j in peers])
            left = sorted(set(left)-set(peers))
    return sorted(result)


def capacity(h):
    # Increasing t adds a positive diagonal. The test is monotone.
    low,high,proof = 0,len(h)+1,dict(square=0)
    while low+1<high:
        mid = (low+high)//2
        candidate = exclude(h,mid)
        if candidate is None:
            low = mid
        else:
            high,proof = mid,candidate
    # The edges incident to an independent set are counted at most once.
    remaining = sum(map(len,h))//2
    for c,d in enumerate(sorted(map(len,h))):
        remaining -= d
        if remaining<0:
            if c<high-1:
                return c,dict(degrees=True)
            break
    return high-1,proof


def layer_cover(g,k,bags):
    """A cover is a proposal only. Verify a genuine label template before use."""
    n = len(g)
    _,_,support = incidence(n,bags,0)
    forced = {s.bit_length()-1 for s in support if s.bit_count()==1}
    remaining = sorted(set(range(len(bags)))-forced)
    h = missing(n,bags)
    parts = odd_layers.layers(h)
    if not parts:
        return
    proposed = odd_layers.witness(h,parts,len(bags)-k,capacity)
    if proposed is not None:
        omit = {remaining[i] for i in proposed}
        selected = [b for i,b in enumerate(bags) if i not in omit]
        return cover(g,k,selected)


def discover(g,k,bags,steps=128,*,layers=True):
    n = len(g)
    cuts = sorted({b.bit_count() for b in bags},reverse=True)
    for cut in cuts+[0]:
        model = incidence(n,bags,cut)
        w = learn(n,k,model,steps)
        if w:
            return dict(cut=cut,weights=w)
    t = len(bags)-k
    if t>0 and len(bags)<=128:
        h = missing(n,bags)
        direct = exclude(h,t)
        if direct is not None:
            return direct
        previous = None
        for split in (False,True):
            parts = pieces(h,split)
            if len(parts)>1 and parts!=previous:
                caps = [capacity(focus.induced(h,p)) for p in parts]
                if sum(c for c,_ in caps)<t:
                    return dict(parts=caps,split=split)
            previous = parts
        if layers:
            parts = odd_layers.layers(h)
            standard = odd_layers.refute(h,parts,t,capacity)
            if standard is not None:
                return standard
            return layer_matching(h,parts,t)
    if t>0 and layers and 128<len(bags)<=512 and len(g)<=8*len(bags):
        # The cyclic upper bound only needs degree sums on small induced layers.
        h = missing(n,bags)
        parts = odd_layers.layers(h)
        if parts and all(all(len(nb)==2 for nb in focus.induced(h,p)) for p in parts):
            caps = [(len(p)//2,dict(degrees=True)) for p in parts]
            if odd_layers.bound(len(h),parts,caps)<t:
                return dict(layers=caps)
        return layer_matching(h,parts,t)


def layer_matching(h,parts,t):
    caps = []
    for p in parts:
        c = operations.matching_bound(focus.induced(h,p))
        if c is None:
            return
        caps.append((c,dict(matching=True)))
    if parts and odd_layers.bound(len(h),parts,caps)<t:
        return dict(layers=caps)


def verified_bound(h,t,record):
    def valid(sub,r,a):
        return type(a)==int and (len(sub)<r or direction(sub,r,a) is None)
    if 'matching' in record:
        c = operations.matching_bound(h)
        return c is not None and c<t
    if 'degrees' in record:
        return sum(sorted(map(len,h))[:t])>sum(map(len,h))//2
    if 'square' in record:
        return valid(h,t,record['square'])
    cases = record.get('cases',())
    return t>=2 and len(cases)==len(h) and all(
        valid(sub,t-1,a) for sub,a in zip(slices(h),cases))


def checked(g,k,record):
    bags = groups(g)
    if 'weights' in record:
        cut,w = record['cut'],record['weights']
        if (type(cut)!=int or cut<0 or len(w)!=len(g)
                or any(type(x)!=int or x<0 for x in w)):
            return False
        return worst(k,incidence(len(g),bags,cut),w)[0]>0
    t = len(bags)-k
    if t<=0:
        return False
    if 'controls' in record:
        if len(record['controls'])>2*len(g).bit_length():
            return False
        _,_,support = incidence(len(g),bags,0)
        return joint_slices.optimum(len(bags),support,record['controls']).bit_count()<t
    h = missing(len(g),bags)
    if 'layers' in record:
        return odd_layers.check(h,t,record,verified_bound)
    if 'parts' in record:
        caps = record['parts']
        parts = pieces(h,record.get('split',False))
        return (len(caps)==len(parts) and all(
            type(c)==int and c>=0 and verified_bound(focus.induced(h,p),c+1,pr)
            for p,(c,pr) in zip(parts,caps)) and sum(c for c,_ in caps)<t)
    return verified_bound(h,t,record)


def check(rows,bad,proof):
    for ids,table,g,ports in phases.regions(rows,bad):
        if ids[0]==proof['root'] and checked(g,len(table[0]),proof):
            return
    raise ValueError('invalid joint-class certificate')


def solve(rows,bad,*,reduce=True,parity=True,limit=256,steps=128):
    records = []
    for ids,table,g,ports in phases.regions(rows,bad):
        if not 3<=len(g)<=limit:
            continue
        k = len(table[0])
        bags = groups(g)
        if phases.edge(g,ports):
            template = cover(g,k,bags)
            if template is not None:
                records.append((ids[0],template))
                continue
        proof = discover(g,k,bags,steps)
        if (proof is None and k<len(bags)<=512 and phases.edge(g,ports)
                and (len(bags)<=128 or len(g)<=8*len(bags))):
            template = layer_cover(g,k,bags)
            if template is not None:
                records.append((ids[0],template))
                continue
        if proof is None and len(bags)<=128:
            m,_,support = incidence(len(g),bags,0)
            hit = joint_slices.solve(m,support,min(6,2*len(g).bit_length()))
            if hit is not None:
                controls,mask = hit
                if m-mask.bit_count()>k:
                    proof = dict(controls=list(controls))
                elif phases.edge(g,ports):
                    chosen = [b for i,b in enumerate(bags) if not mask>>i&1]
                    template = cover(g,k,chosen)
                    if template is not None:
                        records.append((ids[0],template))
        if proof is not None:
            proof['root'] = ids[0]
            check(rows,bad,proof)
            return 'unsat',None,{'joint':proof}
    if records:
        proof = {'maps':records}
        status,x = phases.finish(rows,bad,proof,checking=False,reduce=reduce,parity=parity)
        if status!='unknown':
            return status,x,{'phase':proof}
    return focus.solve(rows,bad,reduce=reduce,parity=parity)


def replay(rows,bad,cert):
    if 'joint' in cert:
        check(rows,bad,cert['joint'])
        return 'unsat',None
    return focus.replay(rows,bad,cert)


def deductions(equations):
    first = tight.deductions(equations)
    return first if first[0] else borrow.signed(equations,engine=solve)


def construct(equations):
    return borrow.signed(equations,witness=True,engine=solve)
