"""Expose smaller choice networks and run the existing two-input maps on them."""
from collections import defaultdict
from itertools import combinations,product

from . import borrow,local_maps


def network(tables):
    """Give each filling one name. Two fillings conflict on shared positions."""
    rows = []
    hits = defaultdict(set)
    excluded = defaultdict(set)
    index = {}
    for table in tables:
        row = []
        for state in table:
            x = len(index)+1
            index[x] = state
            row.append(x)
            for i,_ in state:
                excluded[x].update(hits[i])
                hits[i].add(x)
        rows.append(row)
    return (*local_maps.network(rows,excluded),index)


def removable(rows,bad,adj,i):
    """Whatever the neighboring choices, at least one local option remains."""
    pool = set(rows[i])
    cost = sum(max((len(pool & bad[y]) for y in rows[j]),default=0) for j in adj[i])
    return cost<len(pool)


def relation(rows,bad,i,j,a,b):
    """Project four rows to two. Return a bijection only if it is forced."""
    if len(rows[i])!=len(rows[j]):
        return
    witnesses = [(u,v) for u,v in product(rows[a],rows[b]) if v not in bad[u]]
    pairs = []
    for x in rows[i]:
        targets = []
        for y in rows[j]:
            if y in bad[x]:
                continue
            if any(u not in bad[x] and u not in bad[y] and
                   v not in bad[x] and v not in bad[y] for u,v in witnesses):
                targets.append(y)
        if len(targets)!=1:
            return
        pairs.append((x,targets[0]))
    if len(set(y for x,y in pairs))==len(pairs):
        return pairs


def find(rows,bad,adj):
    for i,r in enumerate(rows):
        if removable(rows,bad,adj,i):
            return [i]
    # Scan adjacent pairs of witnesses, using only their common neighbors.
    for a,nb in enumerate(adj):
        for b in sorted(nb):
            if b<=a:
                continue
            for i,j in combinations(sorted(nb & adj[b]),2):
                if relation(rows,bad,i,j,a,b):
                    return [j,i,a,b]


def apply(rows,bad,adj,op):
    """Recheck a single deletion or identification and project every conflict."""
    if (len(op) not in (1,4) or any(type(i)!=int or not 0<=i<len(rows) for i in op)
            or len(set(op))!=len(op)):
        raise ValueError('invalid substitution indices')
    j = op[0]
    rename = {}
    if len(op)==1:
        if not removable(rows,bad,adj,j):
            raise ValueError('row may run out of options')
    else:
        _,i,a,b = op
        pairs = relation(rows,bad,i,j,a,b)
        if not pairs:
            raise ValueError('no forced correspondence')
        rename = {y:x for x,y in pairs}
    small = rows[:j]+rows[j+1:]
    kept = {x for row in small for x in row}
    projected = {x:bad[x]&kept for x in kept}
    for y,x in rename.items():
        for z in bad[y]&kept:
            if z==x:
                raise ValueError('incompatible correspondence')
            projected[x].add(z)
            projected[z].add(x)
    return small,projected,rename


def run(rows,bad,record=None,*,palettes=True):
    from . import palette_sets
    if record is None and palettes:
        proof = palette_sets.discover(rows,bad)
        if proof:
            record = dict(palettes=proof)
    if record is not None and set(record)=={'palettes'}:
        return *palette_sets.replay(rows,bad,record['palettes']),record
    start,original = rows,bad
    history = []
    ops = []
    if record is not None and set(record)!={'projection','maps'}:
        raise ValueError('unexpected substitution record')
    while rows and all(rows):
        adj = borrow.adjacency(rows,bad)
        if record is None:
            op = find(rows,bad,adj)
            if op is None:
                break
        else:
            if len(ops)==len(record['projection']):
                break
            op = record['projection'][len(ops)]
        j = op[0] if op else None
        small,projected,rename = apply(rows,bad,adj,op)
        history.append((j,rows[j],{x:bad[x] for x in rows[j]},rename))
        rows,bad = small,projected
        ops.append(op)
    if record is None:
        status,choice,proof = borrow.solve(rows,bad,parity=False)
        record = dict(projection=ops,maps=proof)
    else:
        if ops!=record['projection'] or record['maps']['end'] not in ('empty','binary','unknown'):
            raise ValueError('invalid terminal record')
        status,choice = borrow.replay(rows,bad,record['maps'])
    if status=='sat':
        chosen = list(choice)
        for j,row,blocked,rename in reversed(history):
            values = set(chosen)
            y = next((x for x in row if (not rename or rename[x] in values)
                      and not blocked[x]&values),None)
            if y is None:
                raise ArithmeticError('could not lift substitution')
            chosen.insert(j,y)
        choice = tuple(chosen)
        if not borrow.valid(start,original,choice):
            raise ArithmeticError('invalid lifted witness')
    return status,choice,record


def from_tables(tables,core,record=None):
    """Exact equivalence requires a fixed total size and one use per position."""
    if any(not table for table in tables) or sum(len(t[0]) for t in tables)!=len(core):
        raise ValueError('tables do not fill the tight set')
    for table in tables:
        for state in table:
            positions = {i for i,x in state}
            if len(positions)!=len(state) or len(state)!=len(table[0]) or not positions<=core:
                raise ValueError('invalid local filling')
    rows,bad,index = network(tables)
    status,choice,record = run(rows,bad,record)
    if status=='sat':
        answer = dict(v for x in choice for v in index[x])
        if answer.keys()!=core:
            raise ArithmeticError('incomplete cover')
        return 'possible',answer,record
    return ('impossible' if status=='unsat' else 'unknown'),None,record


def signed(equations,*,witness=False):
    """Run on guarded lists. The existing driver verifies any full answer."""
    def engine(rows,bad,**kwargs):
        return run(rows,bad)
    return borrow.signed(equations,witness=witness,engine=engine)


def guarded(rows,ids,a):
    """A necessary network when a signed switch activates the named triples."""
    if (type(a)!=int or a==0 or not ids or
            any(type(i)!=int or not 0<=i<len(rows) for i in ids) or len(set(ids))!=len(ids)):
        raise ValueError('invalid guard or row indices')
    lists = []
    for i in ids:
        row = rows[i]
        if len(row)!=4 or -a not in row or len(set(map(abs,row)))!=4:
            raise ValueError('missing guard or ambiguous options')
        lists.append(tuple(x for x in row if x!=-a))
    terms = {x for row in lists for x in row}
    if len(terms)!=3*len(ids):
        raise ValueError('overlapping lists')
    excluded = {x:({-x} & terms) for x in terms}
    for row in rows:
        active = terms.intersection(row)
        for x in active:
            excluded[x].update(active-{x})
    return local_maps.network(lists,excluded)


def discover(rows,offers):
    for a,items in sorted(offers.items()):
        if len(items)<3 or not all(len(opts)==3 for i,opts in items):
            continue
        ids = [i for i,opts in items]
        lists,bad = guarded(rows,ids,a)
        if not any(len(ns)>2 for ns in bad.values()):
            continue
        status,_,proof = run(lists,bad)
        if status=='unsat':
            yield dict(active=a,lists=ids,substitution=proof)


def verify(rows,step):
    if set(step)!={'active','lists','substitution'} or not isinstance(step['substitution'],dict):
        raise ValueError('invalid substitution step')
    lists,bad = guarded(rows,step['lists'],step['active'])
    if run(lists,bad,step['substitution'])[0]!='unsat':
        raise ValueError('activation was not refuted')
