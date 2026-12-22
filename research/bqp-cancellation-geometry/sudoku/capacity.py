"""A switch, h+1 pigeons and h holes, compiled to ordinary Sudoku."""
from collections import defaultdict
from random import Random

from .unique_family import Board, compile_graph
from .thirds import groups


def instance(h,*,balanced=False):
    if h < 3:
        raise ValueError('at least three holes')
    pigeons = h if balanced else h+1
    values = [False,True]
    rules = [(0,1)]
    for i in range(pigeons):
        rules.append((1,*range(len(values),len(values)+h)))
        values.extend([False]*h)
    for i in range(pigeons):
        for k in range(i):
            for j in range(h):
                rules.append((2+i*h+j,2+k*h+j,len(values)))
                values.append(True)
    return rules,values


def ternary(rules,values):
    """Replace long exact-one groups with equivalent chains of width at most three."""
    values = list(values)
    out = []
    for g in rules:
        while len(g)>3:
            # Carry c=a+b is Boolean since a,b are mutually exclusive.
            a,b,*tail = g
            c = len(values)
            values.extend([values[a] or values[b],not (values[a] or values[b])])
            out.extend([(a,b,c+1),(c,c+1)])
            g = (c,*tail)
        out.append(g)
    return out,values


def puzzle(h,*,balanced=False,chain=False):
    system = instance(h,balanced=balanced)
    if chain:
        system = ternary(*system)
    graph = compile_graph(*system)
    board = Board(graph)
    return board,board.source_cell(graph)


def scramble(board,seed):
    rows,cols = defaultdict(set),defaultdict(set)
    for i,j in board.holes:
        t = board.latin(i,j)
        rows[i].add(t)
        cols[j].add(t)
    rng = Random(seed)
    def perm(key):
        xs = sorted(key)
        return dict(zip(xs,rng.sample(xs,len(xs))))
    rp,cp = perm(rows),perm(cols)
    digit = perm(set().union(*rows.values()))
    holes = {(rp[i],cp[j]) for i,j in board.holes}
    r = {rp[i]:{digit[t] for t in v} for i,v in rows.items()}
    c = {cp[i]:{digit[t] for t in v} for i,v in cols.items()}
    solution = {(rp[i],cp[j]):digit[board.latin(i,j)] for i,j in board.holes}
    return (holes,r,c),solution


def bottlenecks(equations):
    """Find a partition into too few conflict cliques. Failure means no deduction."""
    from itertools import combinations
    eqs = {tuple(sorted(g)) for g in equations}
    uses = defaultdict(list)
    conflicts = defaultdict(set)
    for g in eqs:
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
        # Components using only cross-row conflicts suggest a cheap partition.
        # A suggested part must be pairwise incompatible, not merely connected.
        unseen = set(owner)
        parts = []
        while unseen:
            pending = [unseen.pop()]
            part = set(pending)
            while pending:
                x = pending.pop()
                for y in conflicts[x]:
                    if y in unseen and owner[x]!=owner[y]:
                        pending.append(y)
                        part.add(y)
                        unseen.remove(y)
            if any(not (part-{x}) <= conflicts[x] for x in part):
                break
            parts.append(part)
        else:
            if len(parts)<len(rows):
                yield common,rows,parts


def join_chains(equations):
    """Eliminate a complementary literal with one incidence of each sign.

    Replacing the two rows by one cannot increase total length or row count.
    Use the result only for detecting shortages. Keep all originals for propagation.
    """
    rows = sorted({tuple(sorted(g)) for g in equations})
    while True:
        uses = defaultdict(list)
        for i,g in enumerate(rows):
            for x in g:
                uses[x].append(i)
        done = set()
        new = []
        for x in sorted(uses):
            if x<=0 or len(uses[x])!=1 or len(uses.get(-x,()))!=1:
                continue
            i,j = uses[x][0],uses[-x][0]
            if i==j or i in done or j in done:
                continue
            merged = tuple(sorted(y for y in rows[i]+rows[j] if abs(y)!=x))
            if len(merged)<2 or len({abs(y) for y in merged})!=len(merged):
                continue
            done.update((i,j))
            new.append(merged)
        if not new:
            return rows
        rows = [g for i,g in enumerate(rows) if i not in done]+new


def solve(holes,rows,cols,*,capacity=True,join=True):
    """Compressed strip interface. No access to h, row roles or a proposed answer."""
    from .arithmetic import binary_moves, from_groups, propagate, Inconsistent
    d,starts = groups(holes,rows,cols)
    eqs = [tuple(d.find(x) for x in group) for group in d.long]
    fixed = binary_moves(from_groups(eqs))
    propagate(eqs,fixed)
    before = len(fixed)
    certificates = []
    if capacity:
        for lit,targets,parts in bottlenecks(join_chains(eqs) if join else eqs):
            if fixed.get(abs(lit),int(lit>0))!=int(lit>0):
                raise Inconsistent('capacity conflict')
            fixed[abs(lit)] = int(lit>0)
            certificates.append((len(targets),len(parts)))
        propagate(eqs,fixed)
    answer = {}
    for (i,j),start in starts.items():
        for v,color in enumerate(sorted(rows[i]&cols[j]),start):
            x = d.find(v)
            if fixed.get(abs(x))==int(x>0):
                if (i,j) in answer:
                    raise Inconsistent('two values in a cell')
                answer[i,j] = color
    return answer,before,certificates
