"""Filter candidate pairs by checking their common support in every exact-one group."""
from .sudoku import bitlist, read, singles, structure


def support(n,live,forbidden=()):
    groups,conflicts = structure(n)
    live = singles(n,live)
    if not live:
        return 0,{}
    allowed = {x:live & ~conflicts[x.bit_length()-1] | x for x in bitlist(live)}
    for x,y in forbidden:
        if x&live and y&live:
            allowed[x] &= ~y
            allowed[y] &= ~x
    return filter_pairs(live,groups,allowed)


def filter_pairs(live,groups,allowed):
    """Shared exact-one propagation on one-hot identifiers, independent of geometry."""
    todo = set(allowed)
    units = sorted({g&live for g in groups},key=int.bit_count)
    while todo:
        x = todo.pop()
        row = old = allowed[x]
        for g in units:
            # Each remaining y needs a z in g compatible with both x and y.
            if g&x:
                continue
            union = 0
            for z in bitlist(g&row):
                union |= allowed[z]
            row &= union
            if not row:
                break
        if not row&x:
            row = 0
            live &= ~x
        if row==old:
            continue
        allowed[x] = row
        todo.add(x)
        for y in bitlist(old ^ row):
            allowed[y] &= ~x
            todo.add(y)
    if any(not live&g for g in groups):
        return 0,{}
    return live,allowed


def deduce(grid,limit=24):
    """Apply integer projection and common support, then bounded one-step trials."""
    from collections import Counter
    from .sudoku import start
    from .arithmetic import integers

    n,live = start(grid)
    groups,conflicts = structure(n)
    live = integers(n,live,Counter())
    trials = []
    while live:
        live,allowed = support(n,live)
        if not live or read(n,live) or len(trials)>=limit:
            break
        units = sorted((g&live for g in groups if (g&live).bit_count()>1),
                       key=int.bit_count)
        active = set().union(*(set(bitlist(g)) for g in units))
        mask = sum(active)
        excluded = [(x,y) for x in active
                    for y in bitlist(mask & ~conflicts[x.bit_length()-1] & ~allowed[x])
                    if x<y]
        for x in dict.fromkeys(x for g in units for x in bitlist(g)):
            if len(trials)>=limit:
                return live,trials
            sub,_ = support(n,allowed[x],excluded)
            trials.append((x.bit_length()-1, bool(sub)))
            if not sub:
                live &= ~x
                break
        else:
            break
    return live,trials
