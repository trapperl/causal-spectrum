"""Affine planes with omitted parallel constraints and shared whole columns."""
from itertools import product
from .balance_family import blocks,LOW
from .unique_family import Board,compile_graph

WORDS = tuple(w for w in product(range(2),repeat=7) if sum(w) in (0,4,5))


def planes(holes):
    """Column 1 of each plane is column 0 of the next. Both must be omitted."""
    for j,h in enumerate(holes):
        if not 1<=h<=7 or (j<len(holes)-1 and h<2):
            raise ValueError('invalid number of omitted lines')
        columns = [j,j+1]+list(range(len(holes)+1+5*j,len(holes)+6+5*j))
        for line,kind in blocks(2):
            if kind==LOW and line[0]//7<h:
                continue
            yield tuple(7*columns[x//7]+x%7 for x in line)


def system(holes):
    if not holes:
        raise ValueError('empty chain')
    values = [True]*(7*(6*len(holes)+1))
    groups = []
    for line in planes(holes):
        start = len(values)
        values.extend(not any(w) for w in WORDS)
        groups.append(tuple(range(start,len(values))))
        for i,x in enumerate(line):
            groups.append((x,)+tuple(start+j for j,w in enumerate(WORDS) if w[i]))
    return groups,values


def puzzle(h):
    return Board(compile_graph(*system([h])))
