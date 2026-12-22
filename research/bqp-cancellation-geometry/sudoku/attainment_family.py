"""Represent graph 3-coloring by tight groups, each with three possible fillings."""
from itertools import combinations


def degree_five(edges):
    """One copy per incidence. Two adjacent auxiliaries force neighboring copies equal."""
    edges = list(edges)
    copies = {}
    out = []
    n = 2*len(edges)
    for i,(a,b) in enumerate(edges):
        if a==b:
            raise ValueError('expected a loop-free graph')
        copies.setdefault(a,[]).append(2*i)
        copies.setdefault(b,[]).append(2*i+1)
        out.append((2*i,2*i+1))
    for chain in copies.values():
        for x,y in zip(chain,chain[1:]):
            out.extend([(n,n+1),(x,n),(x,n+1),(y,n),(y,n+1)])
            n += 2
    return n,out


def color_tables(n,edges):
    """A vertex claims its color at incident edges. Each edge claims the unused color."""
    tables = []
    base = 3*len(edges)
    incident = [[] for _ in range(n)]
    for j,(a,b) in enumerate(edges):
        if not (0<=a<n and 0<=b<n and a!=b):
            raise ValueError('invalid edge')
        incident[a].append(j)
        incident[b].append(j)
    for ids in incident:
        if not 1<=len(ids)<=5:
            raise ValueError('expected degrees between one and five')
        fill = 5-len(ids)
        pad = tuple(range(base,base+fill))
        tables.append([tuple(3*j+a for j in ids)+pad for a in range(3)])
        base += fill
    for j in range(len(edges)):
        tables.append([(3*j+a,*range(base,base+4)) for a in range(3)])
        base += 4
    return tables


def projected(tables):
    """Hide the tables as arity-five exclusions with three values per position."""
    supports = [set().union(*table) for table in tables]
    labels = [[] for _ in range(5*len(tables))]
    for g,support in enumerate(supports):
        for i in support:
            labels[i].append(g)
    for i,groups in enumerate(labels):
        if len(groups)==1:
            # Never occur in a filling. Keep the input domains uniform.
            for k in (1,2):
                extra = (groups[0]+k)%len(tables)
                supports[extra].add(i)
                groups.append(extra)
        if len(groups)!=3 or len(set(groups))!=3:
            raise ValueError('expected three distinct groups')
    bad = set()
    for g,support in enumerate(supports):
        for s in combinations(sorted(support),5):
            if s not in tables[g]:
                bad.add(tuple((i,labels[i].index(g)) for i in s))
    return [(0,1,2)]*len(labels),bad
