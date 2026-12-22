"""Project exact-one equations onto integers without selecting a modulus."""
from math import gcd
from collections import Counter


class Inconsistent(ValueError):
    """A necessary condition for a Boolean solution failed."""


def add(target, source, factor):
    """target += factor * source."""
    for j, a in source.items():
        val = target.get(j, 0) + a*factor
        if val:
            target[j] = val
        else:
            target.pop(j, None)


def triangular(equations):
    """Integer echelon by row swaps, sign changes and Euclidean subtraction."""
    piv = {}
    for original, rhs in equations:
        row = {i:a for i,a in original.items() if a}
        while row:
            i = min(row)
            if row[i] < 0:
                row = {j:-a for j,a in row.items()}
                rhs = -rhs
            if i not in piv:
                piv[i] = row,rhs
                break
            old,b = piv[i]
            if row[i] < old[i]:
                piv[i] = row,rhs
                row,rhs,old,b = old,b,row,rhs
            q = row[i]//old[i]
            add(row, old, -q)
            rhs -= q*b
        else:
            if rhs:
                raise Inconsistent('zero row with nonzero right side')
    return piv


def bezout(a,b):
    """Return g,s,t with s*a+t*b=g>0."""
    r,h = a,b
    s,u,t,v = 1,0,0,1
    while h:
        q = r//h
        r,h,s,u,t,v = h,r-q*h,u,s-q*u,v,t-q*v
    return (r,s,t) if r>0 else (-r,-s,-t)


def pivot_free(forms, row, rhs):
    """Remove one degree of freedom from a primitive integer equation.

    forms maps original variables to (coefficient dictionary, constant).
    Column operations change the free parameters, never the set of solutions.
    """
    i = min(row,key=lambda k:abs(row[k]))
    if abs(row[i])!=1:
        for j in sorted(row,key=lambda k:abs(row[k])):
            if i==j:
                continue
            a,b = row[i],row.pop(j)
            g,s,t = bezout(a,b)
            # [old_i,old_j] = [[s,-b/g],[t,a/g]] [new_i,new_j]
            for f,_ in forms.values():
                if i not in f and j not in f:
                    continue
                x,y = f.pop(i,0),f.pop(j,0)
                c,e = s*x+t*y,(a*y-b*x)//g
                if c:
                    f[i] = c
                if e:
                    f[j] = e
            row[i] = g
            if g==1:
                break
    sign = row.pop(i)
    assert abs(sign)==1
    for j,(f,c) in forms.items():
        a = f.pop(i,0)*sign
        if a:
            add(f,row,-a)
            forms[j] = f,c+rhs*a


def parameterize(n,equations):
    """All integer solutions, before imposing the individual Boolean domains."""
    piv = triangular(equations)
    forms = {}
    for i in reversed(range(n)):
        if i not in piv:
            forms[i] = {i:1},0
            continue
        old,rhs = piv.pop(i)
        row = {i:old.pop(i)}
        for j,a in old.items():
            f,c = forms[j]
            rhs -= a*c
            add(row,f,a)
        common = gcd(*row.values())
        if rhs%common:
            raise Inconsistent('row divisor does not divide right side')
        if common!=1:
            row = {j:a//common for j,a in row.items()}
            rhs //= common
        if row[i]==1:
            del row[i]
            forms[i] = {j:-v for j,v in row.items()},rhs
        else:
            forms[i] = {i:1},0
            pivot_free(forms,row,rhs)
    return forms


def project(n,equations):
    """Coordinate i ranges over c + g*Z. Period zero means an exact constant."""
    forms = parameterize(n,equations)
    result = {}
    for i,(f,c) in forms.items():
        g = gcd(*f.values())
        result[i] = (c%g if g else c),g
    return result


def binary_moves(projections):
    moves = {}
    for i,(v,g) in projections.items():
        if g==1:
            continue
        if v not in (0,1):
            raise Inconsistent('neither zero nor one possible')
        moves[i] = v
    return moves


def from_groups(groups):
    """Groups of signed, nonzero candidate IDs. Negative ID means complement."""
    groups = list(groups)
    degree = Counter(abs(x) for group in groups for x in group)
    order = {x:i for i,x in enumerate(sorted(degree,key=lambda j:(degree[j],j)))}
    def equations():
        for group in groups:
            row = {}
            rhs = 1
            for x in group:
                i = order[abs(x)]
                row[i] = row.get(i,0)+(1 if x>0 else -1)
                rhs -= x<0
            yield row,rhs
    coords = project(len(order),equations())
    return {x:coords[i] for x,i in order.items()}


def propagate(equations,moves):
    """Complete single choices on compressed binary groups. No modular arithmetic."""
    from collections import defaultdict
    uses = defaultdict(list)
    for i,group in enumerate(equations):
        for x in group:
            uses[abs(x)].append(i)
    pending = list(range(len(equations)))
    while pending:
        group = equations[pending.pop()]
        unknown = [x for x in group if abs(x) not in moves]
        selected = sum(moves.get(abs(x))==int(x>0) for x in group)
        if selected>1 or (not selected and not unknown):
            raise Inconsistent('impossible group')
        if selected or len(unknown)==1:
            for x in unknown:
                val = int((x>0) != bool(selected))
                if abs(x) in moves:
                    if moves[abs(x)]!=val:
                        raise Inconsistent('conflicting requirements')
                else:
                    moves[abs(x)] = val
                    pending.extend(uses[abs(x)])


def strip(holes,rows,cols):
    """Inputs as in thirds.solve. Only the two-choice wiring is reused."""
    from .thirds import groups
    d,starts = groups(holes,rows,cols)
    eqs = [tuple(d.find(x) for x in ids) for ids in d.long]
    projections = from_groups(eqs)
    moves = binary_moves(projections)
    first = set(moves)
    propagate(eqs,moves)
    result = {}
    periods = {}
    for (i,j),start in starts.items():
        for index,a in enumerate(sorted(rows[i]&cols[j]),start):
            s = d.find(index)
            if moves.get(abs(s))==int(s>0):
                if (i,j) in result:
                    raise Inconsistent('two selections in one cell')
                result[i,j] = a
                if abs(s) in first:
                    periods[i,j] = projections[abs(s)][1]
    stats = dict(candidates=len(d.link)-1,components=len(projections),
                 periods=dict(sorted(Counter(g for c,g in projections.values()).items())),
                 initial=len(periods),final=len(result))
    return result,periods,stats


def integers(n,live,counts):
    """Run singles and exact integer projection to a fixed point."""
    from .sudoku import structure, singles, read, bitlist
    groups,_ = structure(n)
    while live:
        live = singles(n,live)
        if not live or read(n,live):
            return live
        active = [g&live for g in groups if (g&live).bit_count()>1]
        try:
            projections = from_groups(tuple(b.bit_length() for b in bitlist(g)) for g in active)
            fixed = binary_moves(projections)
        except Inconsistent:
            return 0
        if not fixed:
            return live
        for j,value in fixed.items():
            counts[projections[j][1]] += 1
            b = 1 << (j-1)
            if value:
                live &= ~groups[(j-1)//n] | b
            else:
                live &= ~b
    return 0


def solve(grid, *, use_pairs=True):
    """Research solver. Returns (status, grid or None, diagnostic counts).

    Never guesses a completion or calls the recursive search.
    """
    from .sudoku import start, read, trial
    n,live = start(grid)
    counts = Counter()
    live = integers(n,live,counts)
    stats = dict(periods=dict(counts),remaining=live.bit_count(),outer=0,inner=0)
    if use_pairs and live and not read(n,live):
        learned = dict(inner=0,pairs=True,learned=0)
        outer = [0]
        live = trial(n,live,[],outer,learning=learned)
        stats.update(outer=outer[0],inner=learned['inner'])
    ans = read(n,live)
    status = 'contradiction' if not live else ('solved' if ans else 'unresolved')
    return status,ans,stats
