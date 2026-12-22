"""Binary projection for plain exact-one groups or a compact Sudoku strip."""
from collections import Counter
from .thirds import groups,propagate
from .partners import filter_pairs
from .sudoku import forms,insert,bitlist


def projection(equations):
    """Return all forced Boolean values from signed exact-one rows modulo 2."""
    equations = tuple(tuple(row) for row in equations)
    frequency = Counter(abs(x) for row in equations for x in row)
    keys = sorted(frequency,key=lambda x:(frequency[x],x))
    index = {x:i for i,x in enumerate(keys,1)}
    pivots = {}
    for g in equations:
        row = 1
        for x in g:
            row ^= (1<<index[abs(x)]) | int(x<0)
        insert(pivots,row)
    affine = forms(pivots,len(keys))
    if affine is None:
        return None,len(pivots)
    fixed = {x:affine[i] for x,i in index.items() if affine[i] in (0,1)}
    return fixed,len(pivots)


def reduce_events(live,units,allowed):
    """Alternate pair support with binary equations, preserving every solution."""
    stats = Counter()
    while live:
        live,allowed = filter_pairs(live,units,{x:allowed[x]&live for x in bitlist(live)})
        if not live or all((g&live).bit_count()==1 for g in units):
            break
        equations = [tuple(x.bit_length() for x in bitlist(g&live)) for g in units]
        fixed,_ = projection(equations)
        stats['passes'] += 1
        if fixed is None:
            return 0,{},dict(stats)
        smaller = live
        for i,v in fixed.items():
            x = 1<<(i-1)
            smaller &= allowed[x] if v else ~x
        if smaller==live:
            break
        stats['removed'] += live.bit_count()-smaller.bit_count()
        live = smaller
    return live,allowed,dict(stats)


def strip(holes,rows,cols):
    # Reuse the sign representation. The Boolean variable for a positive
    # representative is 1 on selection. Negative occurrences use 1 + x.
    signs,starts = groups(holes,rows,cols)
    equations = [tuple(signs.find(x) for x in g) for g in signs.long]
    pinned,rank = projection(equations)
    if pinned is None:
        raise ArithmeticError('inconsistent parity equations')
    # The existing propagation helper stores signs 1 (false) and 2 (true).
    fixed = {x:1+v for x,v in pinned.items()}
    initial = len(fixed)
    propagate(signs,fixed)
    answer = {}
    for (r,c),start in starts.items():
        for k,digit in enumerate(sorted(rows[r]&cols[c]),start):
            value = signs.find(k)
            if fixed.get(abs(value))==(2 if value>0 else 1):
                if (r,c) in answer:
                    raise ArithmeticError('two digits in a cell')
                answer[r,c] = digit
    return answer,dict(placements=len(signs.link)-1,
                       variables=len({abs(x) for row in equations for x in row}),
                       rank=rank,forced=initial,propagated=len(fixed)-initial)
