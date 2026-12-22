"""Unlabelled choice problems with cyclic or incomplete resource lists."""
from .capacity import ternary
from .unique_family import Board,compile_graph


def encode(lists,split=True):
    """An option consumes a set of resources. The off switch builds the clues."""
    rows = []
    values = [True]
    used = []
    for i,options in enumerate(lists):
        choices = []
        for option in options:
            j = len(values)
            values.append(False)
            choices.append(j)
            used.append((i,j,set(option)))
        rows.append((0,*choices))
    for k,(i,x,mask) in enumerate(used):
        for j,y,other in used[:k]:
            if i!=j and mask&other:
                rows.append((x,y,len(values)))
                values.append(True)
    return ternary(rows,values) if split else (rows,values)


def cyclic(n,d=2):
    return [[{(c,(j+c*i)%n) for c in range(d)} for j in range(n)] for i in range(n)]


def crowded(n):
    """n+1 rows share n resources. The last three have a surplus."""
    return [[{i} for i in range(n)] for _ in range(n+1)]+[
        [{i} for i in range(n-1,n+5)] for _ in range(3)]


def puzzle(lists):
    return Board(compile_graph(*encode(lists)))
