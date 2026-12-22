"""Pass implicit path relations to the existing integer learner."""
from .arithmetic import Inconsistent,parameterize
from .invent_integer import fits,invariants


def representatives(layers):
    """Generate an integer affine spanning set of labels of complete paths.

    Every edge (source,label,destination) advances exactly one layer.
    All first-layer sources and last-layer destinations are allowed.
    """
    layers = [list(layer) for layer in layers]
    if not layers:
        return {()}
    prefix = [{u:() for u,x,v in layers[0]}]
    for edges in layers:
        p = prefix[-1]
        prefix.append({v:p[u]+(x,) for u,x,v in edges if u in p})
    suffix = {v:() for u,x,v in layers[-1]}
    out = set()
    for j in reversed(range(len(layers))):
        p = prefix[j]
        for u,x,v in layers[j]:
            if u in p and v in suffix:
                out.add(p[u]+(x,)+suffix[v])
        suffix = {u:(x,)+suffix[v] for u,x,v in layers[j] if v in suffix}
        if j:
            out.update(p[u]+suffix[u] for u in p.keys()&suffix.keys())
    return out


def project(relations,domains):
    """One shared integer solve on compressed table generators, then test labels."""
    options = {g:tuple(sorted(v)) for g,v in domains.items()}
    if any(not v for v in options.values()):
        raise Inconsistent('empty domain')
    ids = {(g,i):j for j,(g,i) in enumerate(
        (g,i) for g,v in options.items() for i in range(1,len(v)))}
    n = len(ids)
    eqs = []
    for cols,words in relations:
        if len(set(cols))!=len(cols):
            raise ValueError('repeated column')
        rows = tuple(sorted({tuple(options[g].index(t) for g,t in zip(cols,w,strict=True))
                             for w in words}))
        if not rows:
            raise Inconsistent('no complete paths')
        keys,laws = invariants(tuple(len(options[g]) for g in cols),rows)
        for m,coeff in laws:
            row = {ids[cols[i],x]:a for (i,x),a in zip(keys,coeff[1:]) if a}
            if m:
                row[n] = -m
                n += 1
            eqs.append((row,-coeff[0]))
    forms = parameterize(n,eqs)
    out = {}
    for g,v in options.items():
        out[g] = frozenset(t for i,t in enumerate(v)
                           if fits(forms,[(ids[g,j],int(i==j)) for j in range(1,len(v))]))
        if not out[g]:
            raise Inconsistent('no integral label')
    return out
