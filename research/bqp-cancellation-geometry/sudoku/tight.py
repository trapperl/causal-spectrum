"""Find capacity shortages and saturated groups among overlapping conflicts."""
from collections import Counter,defaultdict,deque
from itertools import combinations

from .arithmetic import Inconsistent,propagate
from . import divisor
from .capacity import join_chains
from .squares import canonical
from .thirds import Signs


def matching_core(adj,m):
    """Find a deficient left set or the union of all tight left sets."""
    left = [-1]*len(adj)
    right = [-1]*m
    for root in range(len(adj)):
        todo = deque([root])
        seen = {root}
        pred = {}
        while todo and left[root]<0:
            i = todo.popleft()
            for j in adj[i]:
                if j in pred:
                    continue
                pred[j] = i
                k = right[j]
                if k<0:
                    while j>=0:
                        i = pred[j]
                        right[j],left[i],j = i,j,left[i]
                    break
                if k not in seen:
                    seen.add(k)
                    todo.append(k)
        if left[root]<0:
            return seen
    # Reverse reachability from unoccupied right vertices. A left vertex
    # that can reach a spare resource cannot be in any tight set.
    uses = [[] for _ in right]
    for i,row in enumerate(adj):
        for j in row:
            uses[j].append(i)
    todo = [j for j,k in enumerate(right) if k<0]
    kept = set(range(len(adj)))
    while todo:
        for i in uses[todo.pop()]:
            if i in kept:
                kept.remove(i)
                todo.append(left[i])
    return kept


def conflicts(groups,extra=()):
    adj = defaultdict(set)
    for row in groups:
        for x,y in combinations(row,2):
            adj[x].add(y)
            adj[y].add(x)
    for x,y in extra:
        adj[x].add(y)
        adj[y].add(x)
    for x in list(adj):
        adj[x].add(-x)
    return adj


def resources(rows,adj):
    """Only use cross-list conflicts. Try the common neighbors of each edge."""
    owner = {x:i for i,row in enumerate(rows) for x in row}
    if len(owner)!=sum(map(len,rows)):
        return
    cross = {x:{y for y in adj[x] if y in owner and owner[y]!=i}
             for x,i in owner.items()}
    seen = set()
    found = set()
    for x,neigh in cross.items():
        for y in neigh:
            if x>=y:
                continue
            c = frozenset({x,y}|(neigh&cross[y]))
            if c in seen:
                continue
            seen.add(c)
            # A shared resource spanning the rows can survive extra
            # triangles. Keep vertices with enough neighbors inside c.
            high = frozenset(z for z in c if len(c&cross[z])>=len(rows)-1)
            for part in (c,high):
                if len(part)>=2 and part not in found and all(
                        part-{z}<=cross[z] for z in part):
                    found.add(part)
                    yield tuple(sorted(part))


def incidence(rows,cliques):
    slots = defaultdict(set)
    for j,c in enumerate(cliques):
        for x in c:
            slots[x].add(j)
    for row in rows:
        yield min(len(slots[x]) for x in row),set().union(*(slots[x] for x in row))


def find(rows,adj):
    """Return local counting certificates, independent of the eventual checker."""
    cliques = sorted(resources(rows,adj))
    for minimum in sorted(set(map(len,cliques)),reverse=True):
        pool = [c for c in cliques if len(c)>=minimum]
        by_row = list(incidence(rows,pool))
        owner = [i for i,(d,nbr) in enumerate(by_row) for _ in range(d)]
        if not owner:
            continue
        core = matching_core([by_row[i][1] for i in owner],len(pool))
        if not core:
            continue
        chosen = sorted({owner[i] for i in core})
        ids = sorted(set().union(*(by_row[i][1] for i in chosen)))
        terms = set().union(*(rows[i] for i in chosen))
        yield tuple(rows[i] for i in chosen),tuple(tuple(x for x in pool[j] if x in terms)
                                                for j in ids)


def verify(groups,adj,proof):
    """Replay one inequality from rows and pair exclusions alone.

    guard is zero when the rows are mandatory. A proof only uses cliques
    on the selected rows. Identical restricted cliques can have multiplicity.
    """
    guard,rows,cliques = proof
    prefix = (guard,) if guard else ()
    terms = set()
    if not rows or not cliques:
        raise ValueError('empty proof')
    for row in rows:
        if (not row or not all(row) or terms.intersection(row)
                or len({abs(x) for x in prefix+tuple(row)})!=len(prefix)+len(row)
                or tuple(sorted(prefix+tuple(row))) not in groups):
            raise ValueError('invalid demand')
        terms.update(row)
    for c in cliques:
        if not c or len(set(c))!=len(c) or not set(c)<=terms or any(
                y not in adj[x] for x,y in combinations(c,2)):
            raise ValueError('invalid capacity')
    hits = Counter(x for c in cliques for x in c)
    demand = sum(min(hits[x] for x in row) for row in rows)
    if demand<len(cliques):
        raise ValueError('unproved capacity')
    if demand>len(cliques):
        if not guard:
            raise Inconsistent('too few groups')
        return [(guard,)]
    # A tight count forces each capacity to be used exactly once when
    # active. Every alternative is false when the guard is true.
    learned = [prefix+tuple(c) for c in cliques]
    for row in rows:
        low = min(hits[x] for x in row)
        learned.extend((-x,) for x in row if hits[x]>low)
    return learned


def learn(groups,extra=(),packs=()):
    """Try all repeated guards on long rows, plus disjoint mandatory row packs."""
    groups = set(canonical(groups))
    adj = conflicts(groups,extra)
    by_guard = defaultdict(list)
    for g in sorted(groups):
        if len(g)>=4 and len(set(map(abs,g)))==len(g):
            for x in g:
                by_guard[x].append(tuple(y for y in g if y!=x))
    trials = [(x,rows) for x,rows in by_guard.items() if len(rows)>=2]
    trials.extend((0,rows) for rows in packs)
    learned = set()
    proofs = []
    for x,rows in trials:
        for part,cliques in find(rows,adj):
            proof = x,part,cliques
            new = set(canonical(verify(groups,adj,proof)))-groups-learned
            if new:
                proofs.append(proof)
                learned.update(new)
            if x and (x,) in learned:
                break
    return sorted(learned),proofs


def contract(equations):
    """Reuse the two-option sign contraction, including arbitrary input signs."""
    ids = {x:i for i,x in enumerate(sorted({abs(y) for g in equations for y in g}),1)}
    signs = Signs()
    signs.link.extend(range(1,len(ids)+1))
    rows = [tuple(ids[abs(x)]*(1 if x>0 else -1) for x in g) for g in equations]
    for g in rows:
        if len(g)==2:
            a,b = (signs.find(abs(x))*(1 if x>0 else -1) for x in g)
            if a==b:
                raise Inconsistent('a literal equals its complement')
            if a!=-b:
                signs.link[abs(a)] = -b if a>0 else b
    mapping = {x:signs.find(i) for x,i in ids.items()}
    reduced = [tuple(mapping[abs(x)]*(1 if x>0 else -1) for x in g)
               for g in equations if len(g)!=2]
    return reduced,mapping


def consequences(groups,adj,proof):
    """Validate the counting proof, then optionally refute its active branch."""
    guard,rows,_ = proof
    learned = verify(groups,adj,proof)
    if guard and (guard,) not in learned:
        core = canonical([(guard,)+tuple(r) for r in rows]+learned)+((-guard,),)
        n = len(rows)
        if n>=2:
            witness = divisor.refute(core,n)
            if witness:
                return learned+[(guard,)],witness
    return learned,None


def replay(joined,records):
    """Verify a stored transcript, independent of discovery and elimination."""
    groups = set(canonical(joined))
    adj = conflicts(groups)
    learned = []
    for proof,weights in records:
        guard,rows,_ = proof
        new = verify(groups,adj,proof)
        if weights is not None:
            core = canonical([(guard,)+tuple(r) for r in rows]+new)+((-guard,),)
            if not guard or not divisor.check(core,len(rows),weights):
                raise ValueError('invalid modular proof')
            new.append((guard,))
        learned.extend(new)
    return learned


def deductions(equations):
    """For signed exactly-one groups. Retain the originals for propagation."""
    reduced,mapping = contract(equations)
    joined = canonical(join_chains(reduced))
    groups = set(joined)
    adj = conflicts(groups)
    _,proofs = learn(joined)
    records = [(p,consequences(groups,adj,p)[1]) for p in proofs]
    fixed = {}
    if records:
        learned = replay(joined,records)
        propagate(list(joined)+learned,fixed)
        propagate(reduced,fixed)
    out = {x:int(fixed[abs(y)]==(y>0)) for x,y in mapping.items() if abs(y) in fixed}
    return out,dict(enumerate(joined)),records


def from_counts(factors,domains,*,borrow=False):
    """Recover signed exactly-one relations from count paths without column names."""
    from .census import paths
    from .path_laws import representatives
    ids = {x:i for i,x in enumerate((x for x,v in domains.items() if len(v)==2),1)}
    rows = []
    for q,a,b,cols in factors:
        if any(len(domains[x])>2 for x in cols) or len(set(cols))!=q:
            continue
        active = [i for i,x in enumerate(cols) if x in ids]
        if not active:
            continue
        words = set()
        for layers in paths(q,a,b,[domains[x] for x in cols]):
            for w in representatives(layers):
                words.add(tuple(int(w[i]==max(domains[cols[i]])) for i in active))
        if not words:
            raise Inconsistent('empty count relation')
        # For a complete signed one-hot table, the rare label on each
        # coordinate is its winning value. Anchor the first bit for arity two.
        first = min(words)
        winner = [int(2*sum(w[i] for w in words)<=len(words)) for i in range(len(active))]
        if len(active)==2:
            winner = [first[0],1-first[1]]
        if all(sum(v==t for v,t in zip(w,winner))==1 for w in words):
            rows.append(tuple(ids[cols[i]]*(1 if v else -1) for i,v in zip(active,winner)))
    fixed,joined,proofs = deductions(rows)
    if borrow and not fixed:
        from .borrow import signed
        fixed,joined,proofs = signed(rows)
    out = {x:frozenset(v) for x,v in domains.items()}
    for x,i in ids.items():
        if i in fixed:
            out[x] = frozenset([sorted(domains[x])[fixed[i]]])
    return out,joined,proofs


def reduce_events(live,units,allowed,cells):
    """Run after pair support stalls. Use actual remaining conflicts as well."""
    from .partners import filter_pairs
    from .sudoku import bitlist
    stats = Counter()
    expanded = list(units)
    owner = {x:i for i,g in enumerate(cells) for x in bitlist(g)}
    scopes = {tuple(sorted({owner[x] for x in bitlist(g)})) for g in units}
    while live:
        live,allowed = filter_pairs(live,expanded,{x:allowed[x]&live for x in bitlist(live)})
        if not live or all((g&live).bit_count()==1 for g in cells):
            break
        def values(g):
            return tuple(x.bit_length() for x in bitlist(g&live))
        groups = [values(g) for g in units]
        menus = [values(g) for g in cells]
        packs = {tuple(menus[i] for i in scope if len(menus[i])>1) for scope in scopes}
        extra = [(x.bit_length(),y.bit_length()) for x in bitlist(live)
                 for y in bitlist(live&~allowed[x]) if x<y]
        stats['passes'] += 1
        try:
            learned,proofs = learn(groups,extra,[pack for pack in sorted(packs) if len(pack)>1])
        except Inconsistent:
            return 0,{},dict(stats)
        if not learned:
            break
        stats['proofs'] += len(proofs)
        before = live,sum(y.bit_count() for y in allowed.values())
        expanded = list(units)
        base,adj = set(canonical(groups)),conflicts(groups,extra)
        for proof in proofs:
            _,weights = consequences(base,adj,proof)
            if weights:
                learned.append((proof[0],))
                stats['modular'] += 1
        stats['equations'] += len(learned)
        for g in learned:
            if len(g)==1 and g[0]<0:
                live &= ~(1<<(-g[0]-1))
            else:
                expanded.append(sum(1<<(x-1) for x in g))
        live,allowed = filter_pairs(live,expanded,{x:allowed[x]&live for x in bitlist(live)})
        if before==(live,sum(y.bit_count() for y in allowed.values())):
            break
    return live,allowed,dict(stats)
