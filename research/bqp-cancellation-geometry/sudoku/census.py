"""Exchange possible totals between directions, points and groups of literals."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import combinations

from .arithmetic import Inconsistent
from .balance import canonical,discover,read_view
from .moments import signature


@lru_cache(4096)
def hist(q,a,b,total):
    """Possible counts of a-lines and b-lines among q lines with the given sum."""
    return tuple((x,y) for y in range(q+1) for x,r in [divmod(total-b*y,a)]
                 if not r and 0<=x<=q-y)


def scenarios(q,a,b):
    """S, number of b-lines, lower bound on pure a-directions."""
    for s in range(q*b+1):
        modes = hist(q,a,b,s)
        # For each possible B, minimize the number of pure a-directions.
        best = {0:0}
        for _ in range(q):
            new = {}
            for k,p in best.items():
                for x,y in modes:
                    new[k+y] = min(new.get(k+y,q+1),p+(x==q))
            best = new
        for B,pure in sorted(best.items()):
            yield s,B,pure


def menu(q,a,b,s,B,pure):
    """Column total and its contribution to true incidences on b-lines."""
    for t in range(q+1):
        # Every line through a true point is nonempty.
        active = 0
        if t:
            y,r = divmod(s-t-(a-1)*q,b-a)
            if r or not 0<=y<=q-pure:
                continue
            active = t*y
        # A false point sees each outside point once.
        options = [y for x,y in hist(q,a,b,s-t) if x>=pure]
        possible = {active}
        for _ in range(q-t):
            possible = {k+y for k in possible for y in options if k+y<=B}
        if B in possible:
            yield t,active


@lru_cache(1024)
def summaries(q,a,b):
    return tuple((s,B,tuple(menu(q,a,b,s,B,p))) for s,B,p in scenarios(q,a,b))


def paths(q,a,b,domains):
    """Project all surviving paths without listing q-tuples of totals."""
    if len(domains)!=q:
        raise ValueError('one domain per column required')
    for s,B,options in summaries(q,a,b):
        if not options:
            continue
        layers = [{(0,0)}]
        for allowed in domains:
            nxt = {(k+t,c+z) for k,c in layers[-1] for t,z in options
                   if t in allowed and k+t<=s and c+z<=b*B}
            layers.append(nxt)
            if not nxt:
                break
        if (s,b*B) not in layers[-1] or len(layers)!=q+1:
            continue
        edges = [[] for _ in domains]
        ends = {(s,b*B)}
        for j in reversed(range(q)):
            prev = set()
            for k,c in ends:
                for t,z in options:
                    if t in domains[j] and (k-t,c-z) in layers[j]:
                        prev.add((k-t,c-z))
                        edges[j].append(((k-t,c-z),t,(k,c)))
            ends = prev
        yield edges


def support(q,a,b,domains):
    result = [set() for _ in domains]
    for layers in paths(q,a,b,domains):
        for j,edges in enumerate(layers):
            result[j].update(t for _,t,_ in edges)
    return tuple(map(frozenset,result))


def exchange(factors,domains,*,tight=False,borrow=False):
    """Optional exchange at the count level, including networks with cycles."""
    from .path_laws import project,representatives
    while True:
        domains,_ = close(factors,domains)
        relations = []
        for q,a,b,cols in factors:
            words = set()
            for layers in paths(q,a,b,[domains[c] for c in cols]):
                words.update(representatives(layers))
            relations.append((cols,words))
        new = project(relations,domains)
        if (tight or borrow) and new==domains:
            from .tight import from_counts
            new,_,_ = from_counts(factors,domains,borrow=borrow)
        if new==domains:
            return domains
        domains = new


def close(factors,domains):
    """Monotone propagation. Factors are (q,a,b,ordered column IDs)."""
    domains = {g:frozenset(v) for g,v in domains.items()}
    if any(not v for v in domains.values()):
        raise Inconsistent('empty initial count domain')
    rounds = 0
    while True:
        new = domains.copy()
        for q,a,b,cols in factors:
            out = support(q,a,b,[domains[g] for g in cols])
            for g,vals in zip(cols,out):
                new[g] = new[g]&vals
                if not new[g]:
                    raise Inconsistent('no compatible column totals')
        if new==domains:
            return domains,rounds
        domains = new
        rounds += 1


def components(neighbors):
    remaining = set(neighbors)
    while remaining:
        todo = [remaining.pop()]
        group = set(todo)
        while todo:
            more = remaining & neighbors[todo.pop()]
            remaining -= more
            group.update(more)
            todo.extend(more)
        yield frozenset(group)


def patches(scopes):
    """Link co-occurrence edges in common triangles. Each table is a clique."""
    graph = defaultdict(set)
    owners = defaultdict(set)
    for i,scope in scopes.items():
        for x,y in combinations(sorted(scope),2):
            graph[x].add(y)
            graph[y].add(x)
            owners[x,y].add(i)
    pending = set(owners)
    while pending:
        todo = [pending.pop()]
        ids = set()
        while todo:
            x,y = todo.pop()
            ids.update(owners[x,y])
            for z in graph[x]&graph[y]:
                for t in (x,y):
                    edge = min(t,z),max(t,z)
                    if edge in pending:
                        pending.remove(edge)
                        todo.append(edge)
        yield tuple(sorted(ids))


def recognize(q,scopes):
    """Check all pair, column and parallel-class hypotheses using only sets."""
    if q<3 or not q*q<=len(scopes)<q*q+q:
        return None
    points = frozenset().union(*scopes)
    if len(points)!=q*q or len({abs(x) for x in points})!=q*q:
        return None
    pairs = Counter(p for line in scopes for p in combinations(sorted(line),2))
    if any(m!=1 for m in pairs.values()):
        return None
    missed = {x:set() for x in points}
    for x,y in combinations(sorted(points),2):
        if (x,y) not in pairs:
            missed[x].add(y)
            missed[y].add(x)
    holes = [c for c in components(missed) if len(c)>1]
    if not holes or any(len(c)!=q for c in holes):
        return None
    known = [line for line in scopes if line.isdisjoint(holes[0])]
    cols = tuple(sorted(holes+known,key=min))
    if len(cols)!=q or frozenset().union(*cols)!=points:
        return None
    cross = set(scopes)-set(known)
    if len(cross)!=q*q or any(len(l&c)!=1 for l in cross for c in cols):
        return None
    # q^2 distinct lines meeting each column once with no repeated pair
    # cover every pair between two columns. Check the direction partition too.
    parallel = {l:{r for r in cross if l.isdisjoint(r)} for l in cross}
    directions = list(components(parallel))
    if len(directions)!=q or any(len(d)!=q or frozenset().union(*d)!=points
                                 for d in directions):
        return None
    return cols


def analyze(rows,links,proofs):
    """Replay from master and link indices. No inferred geometry is trusted."""
    factors = []
    domains = {}
    for proof in proofs:
        if not proof or len(set(proof))!=len(proof):
            raise ValueError('invalid index list')
        scopes = []
        sig = None
        for i in proof:
            if i not in links or not 0<=i<len(rows) or any(
                    not 0<=j<len(rows) for j in links[i]):
                raise ValueError('bad table index')
            v = read_view(rows,i,links[i])
            if not v or not signature(v) or (sig and signature(v)!=sig):
                raise ValueError('invalid weight table')
            sig = signature(v)
            scopes.append(v.terms)
        q,a,b = sig
        cols = recognize(q,scopes)
        if cols is None:
            raise ValueError('missing incidence certificate')
        factors.append((q,a,b,cols))
        for c in cols:
            domains.setdefault(c,set(range(q+1)))
            if c in scopes:
                domains[c].intersection_update((0,a,b))
    return close(factors,domains)


def deductions(equations):
    rows = canonical(equations)
    tables = discover(rows)
    links = {i:v.links for i,v in tables.items()}
    buckets = defaultdict(dict)
    for i,v in tables.items():
        key = signature(v)
        if key:
            buckets[key][i] = v.terms
    proofs = []
    for (q,a,b),scopes in buckets.items():
        for ids in patches(scopes):
            if recognize(q,[scopes[i] for i in ids]):
                proofs.append(ids)
    domains,_ = analyze(rows,links,proofs)
    fixed = {}
    for c,values in domains.items():
        if values=={0} or values=={len(c)}:
            for x in c:
                bit = int((x>0)==(0 not in values))
                if fixed.setdefault(abs(x),bit)!=bit:
                    raise Inconsistent('opposite forced values')
    return fixed,links,proofs


def realize(cols,lines,totals,assigned):
    """Lift one supported 7-column tuple, preserving one incoming arrangement."""
    old = [c for c in cols if c in assigned]
    if len(old)>1:
        raise ValueError('not a forest traversal')
    # The exceptional pattern with five sixes omits one transversal.
    partial = [c for c in cols if 0<totals[c]<7]
    if len(partial)>1:
        missing = set()
        if old and old[0] in partial:
            missing = old[0]-assigned[old[0]]
        line = next(l for l in lines if l not in cols and missing<=l)
        for c in partial:
            assigned[c] = c-line
    for c in cols:
        assigned.setdefault(c,frozenset(sorted(c)[:totals[c]]))


def construct(equations):
    """Try one witness. A failed construction gives no infeasibility claim.

    Only pass this to balance.strip for a requested solution, never reduce_events.
    """
    from .arithmetic import propagate
    fixed,links,proofs = deductions(equations)
    rows = canonical(equations)
    domains,_ = analyze(rows,links,proofs)
    blocks = []
    for proof in proofs:
        tables = [read_view(rows,i,links[i]) for i in proof]
        if signature(tables[0])!=(7,4,5):
            return {},links,proofs
        lines = [v.terms for v in tables]
        cols = recognize(7,lines)
        blocks.append((tables,lines,cols))
    assigned = {}
    trial = fixed.copy()
    while blocks:
        j = max(range(len(blocks)),key=lambda i:sum(c in assigned for c in blocks[i][2]))
        tables,lines,cols = blocks.pop(j)
        if sum(c in assigned for c in cols)>1:
            return {},links,proofs
        allowed = [{len(assigned[c])} if c in assigned else domains[c] for c in cols]
        for k in range(7):
            opts = support(7,4,5,allowed)[k]
            if not opts:
                return {},links,proofs
            allowed[k] = {max(opts)}
        totals = {c:max(v) for c,v in zip(cols,allowed)}
        realize(cols,lines,totals,assigned)
        for c in cols:
            for x in c:
                bit = int((x in assigned[c])==(x>0))
                if trial.setdefault(abs(x),bit)!=bit:
                    return {},links,proofs
        for v in tables:
            pattern = frozenset(x for x in v.terms if trial[abs(x)]==(x>0))
            if pattern not in v.patterns:
                return {},links,proofs
            winner = rows[v.group][v.patterns.index(pattern)]
            if trial.setdefault(abs(winner),int(winner>0))!=int(winner>0):
                return {},links,proofs
    try:
        propagate(equations,trial)
    except Inconsistent:
        return {},links,proofs
    if any(any(abs(x) not in trial for x in g) or
           sum(trial[abs(x)]==(x>0) for x in g)!=1 for g in equations):
        return {},links,proofs
    return trial,links,proofs
