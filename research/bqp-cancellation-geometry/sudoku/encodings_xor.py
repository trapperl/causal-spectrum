"""Front ends only. Each emits lists of unsigned masks, one target, and a decoder."""
from dataclasses import dataclass
from itertools import product
from .bands import shape
from .trellis import column


@dataclass(frozen=True)
class Instance:
    rows: tuple
    target: int
    labels: tuple

    def decode(self,result):
        if result.status!='sat':
            return None
        return tuple(row[i] for row,i in zip(self.labels,result.indices))


def sudoku(grid):
    n,b = shape(grid)
    labels = tuple((d,) if d else tuple(range(1,n+1)) for d in grid)
    rows = tuple(tuple(column(n,b,i,d-1) for d in row) for i,row in enumerate(labels))
    return Instance(rows,(1<<(3*n*n))-1,labels)


def tables(sizes,relations):
    """Variables with domains range(size). Relations give (scope, allowed tuples)."""
    if any(type(d) is not int or d<=0 for d in sizes):
        raise ValueError('positive domain sizes required')
    labels = tuple(tuple(range(d)) for d in sizes)
    variables = [[0]*d for d in sizes]
    options = []
    cursor = 0
    for scope,allowed in relations:
        scope = tuple(scope)
        pieces = []
        mask = 0
        for i in scope:
            if type(i) is not int or not 0<=i<len(sizes):
                raise ValueError('variable out of range')
            one = [1<<(cursor+j) for j in range(sizes[i])]
            for j,bit in enumerate(one):
                variables[i][j] |= bit
                mask |= bit
            cursor += sizes[i]
            pieces.append(one)
        row = []
        for assignment in allowed:
            encoded = mask
            for choices,x in zip(pieces,assignment,strict=True):
                if type(x) is not int or not 0<=x<len(choices):
                    raise ValueError('value outside variable domain')
                encoded ^= choices[x]
            row.append(encoded)
        options.append(tuple(row))
    return Instance(tuple(map(tuple,variables))+tuple(options),(1<<cursor)-1,labels)


def sat3(n,clauses):
    """Signed one-based literals. Permit empty, unit and binary clauses too."""
    if type(n) is not int or n<0:
        raise ValueError('invalid variable count')
    def relations():
        for clause in clauses:
            c = tuple(clause)
            if len(c)>3 or any(type(x) is not int or not 1<=abs(x)<=n for x in c):
                raise ValueError('invalid 3-CNF clause')
            good = [a for a in product(range(2),repeat=len(c))
                    if any(v==int(x>0) for v,x in zip(a,c))]
            yield tuple(abs(x)-1 for x in c),good
    return tables([2]*n,relations())


def coloring(n,edges,colors=3):
    if type(n) is not int or n<0 or type(colors) is not int or colors<=0:
        raise ValueError('invalid vertex or color count')
    allowed = [(i,j) for i in range(colors) for j in range(colors) if i!=j]
    return tables([colors]*n,(((i,j),allowed) for i,j in edges))
