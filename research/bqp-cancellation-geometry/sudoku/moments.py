"""Project the first two counts of true literals on regular families of tables."""
from collections import Counter,defaultdict
from itertools import combinations
from math import gcd

from .arithmetic import Inconsistent
from .thirds import eliminate_rows
from .balance import canonical,discover,read_view


def signature(view):
    weights = sorted(set(map(len,view.patterns)))
    if len(weights)==3 and weights[0]==0:
        return (len(view.terms),*weights[1:])


def totals(n,r,lam,m,a,b):
    """Necessary totals when each point occurs r times and each pair lam times."""
    yield 0
    for s in range(1,n+1):
        high,hrem = divmod(s*(lam*(s-1)-(a-1)*r),b*(b-a))
        low,lrem = divmod(s*((b-1)*r-lam*(s-1)),a*(b-a))
        if hrem or lrem or min(high,low)<0 or high+low>m:
            continue
        # Sum weights of all blocks through any inactive point.
        divisor = gcd(a if low else 0,b if high else 0)
        if s<n and lam*s%divisor:
            continue
        yield s


def project(views):
    """Return the terms and a divisor of their total. Zero means an exact zero."""
    if not views:
        return None
    sig = signature(views[0])
    if not sig or any(signature(v)!=sig for v in views):
        return None
    k,a,b = sig
    points = Counter(x for v in views for x in v.terms)
    n = len(points)
    if n<=k or len(set(points.values()))!=1:
        return None
    pairs = Counter(p for v in views for p in combinations(sorted(v.terms),2))
    if len(pairs)!=n*(n-1)//2 or len(set(pairs.values()))!=1:
        return None
    r = next(iter(points.values()))
    lam = next(iter(pairs.values()))
    return frozenset(points),gcd(*totals(n,r,lam,len(views),a,b))


def verify(rows,links,proof):
    """Reconstruct every table and recompute the deduction from group indices."""
    if not proof or len(set(proof))!=len(proof):
        return None
    tables = []
    for i in proof:
        if i not in links or not 0<=i<len(rows) or any(
                not 0<=j<len(rows) for j in links[i]):
            return None
        v = read_view(rows,i,links[i])
        if v is None:
            return None
        tables.append(v)
    return project(tables)


def candidates(views,covered):
    """Try a whole family, then span small subfamilies from intersecting blocks."""
    buckets = defaultdict(list)
    for i,v in views.items():
        sig = signature(v)
        if sig:
            buckets[sig].append(i)
    for ids in buckets.values():
        if len(ids)<2:
            continue
        yield tuple(ids)
        incident = defaultdict(list)
        join = {}
        for i in ids:
            scope = views[i].terms
            for x in scope:
                incident[x].append(i)
            for pair in combinations(sorted(scope),2):
                join.setdefault(pair,i)
        seen = set()
        tried = set()
        for x,lines in incident.items():
            if x in covered:
                continue
            for i,j in combinations(lines,2):
                if (i,j) in tried:
                    continue
                left,right = views[i].terms,views[j].terms
                if len(left&right)!=1:
                    continue
                # Keep both axes and every line connecting points across them.
                points = set(left|right)
                for u in left-{x}:
                    for v in right-{x}:
                        h = join.get((min(u,v),max(u,v)))
                        if h is not None:
                            points.update(views[h].terms)
                key = frozenset(points)
                if key in seen:
                    continue
                seen.add(key)
                inside = {h for p in points for h in incident[p] if views[h].terms<=points}
                subfamily = tuple(sorted(inside))
                yield subfamily
                # A second pair of axes in the same affine plane spans it again.
                # Elsewhere this shortcut can miss proofs, never justify one.
                if len(inside)<=2*len(points):
                    tried.update(combinations(subfamily,2))
                if x in covered:
                    break


def deductions(equations):
    rows = canonical(equations)
    views = discover(rows)
    links = {i:v.links for i,v in views.items()}
    covered = set()
    proofs = []
    residues = set()
    for proof in candidates(views,covered):
        result = project([views[i] for i in proof])
        if result is None:
            continue
        terms,divisor = result
        if divisor%3 or terms<=covered or (divisor and terms in residues):
            continue
        if verify(rows,links,proof)!=result:
            raise ArithmeticError('invalid moment proof')
        proofs.append(proof)
        if divisor==0:
            covered.update(terms)
        else:
            residues.add(terms)
    if any(-x in covered for x in covered):
        raise Inconsistent('both signs excluded')
    fixed = {abs(x):int(x<0) for x in covered}
    if residues:
        equations = [tuple(sorted(g)) for g in residues]+[(x,) for x in covered]
        for x,sign in eliminate_rows(equations,0).items():
            if sign==0 or fixed.setdefault(x,sign-1)!=sign-1:
                raise Inconsistent('no Boolean value for modular sign')
    return fixed,links,proofs
