"""Reuse conflict components, certifying a bound even for components that are not cliques."""
from itertools import combinations
from .capacity import join_chains
from .squares import canonical, coordinates, matrix, positive, separate


def regions(groups):
    from collections import defaultdict
    uses = defaultdict(list)
    conflicts = defaultdict(set)
    for g in canonical(groups):
        for x in g:
            if len(g)>3:
                uses[x].append(g)
            conflicts[x].add(-x)
        for x,y in combinations(g,2):
            conflicts[x].add(y)
            conflicts[y].add(x)
    for common,rows in sorted(uses.items()):
        if len(rows)<2:
            continue
        owner = {x:i for i,g in enumerate(rows) for x in g if x!=common}
        if len(owner)!=sum(len(g)-1 for g in rows):
            continue
        unseen = set(owner)
        parts = []
        while unseen:
            pending = [min(unseen)]
            unseen.remove(pending[0])
            part = set(pending)
            while pending:
                x = pending.pop()
                for y in conflicts[x]:
                    if y in unseen and owner[x]!=owner[y]:
                        part.add(y)
                        unseen.remove(y)
                        pending.append(y)
            xs = sorted(part)
            edges = [(i,j) for i,j in combinations(range(1,len(xs)+1),2)
                     if xs[j-1] in conflicts[xs[i-1]]]
            parts.append((len(xs),edges))
        if parts and len(parts)<len(rows):
            yield common,len(rows),parts


def local(size,edges,t):
    # Tautology rows declare independent variables. The count equation is linear.
    return coordinates([(i,-i) for i in range(1,size+1)],excluded=edges,count=t)


def cuts(eqs,steps=100):
    for common,demand,parts in regions(join_chains(eqs)):
        t = (demand+len(parts)-1)//len(parts)
        proofs = []
        for size,edges in parts:
            if size<t:
                proofs.append(None)
                continue
            w,_ = separate(*local(size,edges,t),steps=steps)
            if w is None:
                break
            proofs.append(w)
        else:
            yield common,demand,t,proofs


def verify_cut(eqs,certificate):
    lit,k,bound,proofs = certificate
    for common,demand,parts in regions(join_chains(eqs)):
        if common!=lit or k!=demand:
            continue
        if type(bound) is not int or bound<1 or (bound-1)*len(parts)>=k or len(proofs)!=len(parts):
            return False
        for (size,edges),w in zip(parts,proofs):
            if size>=bound and (w is None or not positive(matrix(*local(size,edges,bound),w))):
                return False
        return True
    return False
