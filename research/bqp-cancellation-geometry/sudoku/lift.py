"""All-modulus projections of shared degree-two Sudoku products."""
from collections import Counter
from itertools import combinations, combinations_with_replacement
from math import gcd

from .arithmetic import Inconsistent, add, binary_moves, parameterize
from .sudoku import bitlist, read, singles, start, structure


def projection(form, basis):
    """Project a linear functional of the compact coordinates."""
    row, c = form
    out = {}
    for j, a in row.items():
        f, b = basis[j]
        c += a*b
        add(out, f, a)
    g = gcd(*out.values())
    return c % g if g else c, g


def products(groups, forbidden=()):
    """Yield ((i,) or (i,j), (residue,period)) for all original indicators and pairs.

    Each group contains distinct labels. Extra exclusions are unordered pairs
    of live distinct labels. Free integer parameters need NOT be Boolean.
    """
    groups = list(map(tuple, groups))
    degree = Counter(i for g in groups for i in g)
    ids = sorted(degree, key=lambda i:(degree[i], i))
    pos = {x:i for i,x in enumerate(ids)}
    forms = parameterize(len(ids), (({pos[i]:1 for i in g},1) for g in groups))
    keys = sorted(set().union(*(f for f,c in forms.values())))
    cross = {pair:i for i,pair in enumerate(combinations_with_replacement(keys,2))}
    first = {j:i+len(cross) for i,j in enumerate(keys)}
    linear = {x:({first[j]:a for j,a in forms[i][0].items()},forms[i][1])
              for x,i in pos.items()}

    def multiply(x,y):
        f,c = forms[pos[x]]
        h,b = forms[pos[y]]
        row = {}
        for i,a in f.items():
            for j,v in h.items():
                k = cross[i,j] if i<=j else cross[j,i]
                row[k] = row.get(k,0)+a*v
        add(row,linear[x][0],b)
        add(row,linear[y][0],c)
        return {k:a for k,a in row.items() if a},c*b

    conflicts = {tuple(sorted(pair)) for g in groups for pair in combinations(g,2)}
    conflicts.update(tuple(sorted(pair)) for pair in forbidden)
    rows = []
    for x in ids:
        row,c = multiply(x,x)
        add(row,linear[x][0],-1)
        rows.append((row,linear[x][1]-c))
    for x,y in sorted(conflicts):
        row,c = multiply(x,y)
        rows.append((row,-c))
    basis = parameterize(len(first)+len(cross),sorted(rows,key=lambda r:len(r[0])))
    for i in ids:
        yield (i,),projection(linear[i],basis)
    for p in combinations(sorted(ids),2):
        yield p, (0,0) if p in conflicts else projection(multiply(*p),basis)


def close(n,live,*,pairs=True,fixed_only=False):
    """Repeat projection, Boolean deductions, and singles. Never try a branch.

    fixed_only compares period-zero deductions on integer-feasible systems.
    It still detects integer infeasibility and is not a rational solver.
    """
    all_groups,_ = structure(n)
    learned = set()
    log = []
    while True:
        live = singles(n,live)
        if not live or read(n,live):
            return live,log
        groups = [tuple(bitlist(g&live)) for g in all_groups if (g&live).bit_count()>1]
        active = set().union(*groups)
        learned = {p for p in learned if set(p)<=active}
        conflicts = {tuple(sorted(p)) for g in groups for p in combinations(g,2)}
        before = len(learned)
        old = live
        counts = Counter()
        try:
            for p,(c,g) in products(groups,learned):
                if len(p)==2 and not pairs:
                    break
                if g==1 or (fixed_only and g) or p in conflicts or p in learned:
                    continue
                val = binary_moves({p:(c,g)})[p]
                counts[len(p),g] += 1
                if val:
                    for x in p:
                        live &= ~all_groups[(x.bit_length()-1)//n] | x
                elif len(p)==1:
                    live &= ~p[0]
                else:
                    learned.add(p)
        except Inconsistent:
            return 0,log
        log.append((old.bit_count(),dict(sorted(counts.items()))))
        if old==live and before==len(learned):
            return live,log


def solve(grid,**options):
    n,live = start(grid)
    mask,log = close(n,live,**options)
    ans = read(n,mask)
    return ('contradiction' if not mask else 'solved' if ans else 'unresolved',
            ans,mask.bit_count(),log)
