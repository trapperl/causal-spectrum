"""Support certificates and exact substitutions for signed factor tables."""
from functools import lru_cache
from itertools import combinations
import numpy as np


@lru_cache(maxsize=None)
def support_masks(n):
    # Bit a represents flat (C order) assignment a of an n-axis table.
    full = (1 << (1 << n))-1
    columns = [sum(1 << a for a in range(1 << n) if a & (1 << (n-i-1)))
               for i in range(n)]
    return full, [(i, j, columns[i], columns[i] ^ columns[j])
                  for i,j in combinations(range(n),2)]


def find_pair(qs, table, rank):
    """Return one supported relation with both bit values present."""
    if len(qs) == 2:
        a,b,c,d = table.flat
        if a and d and not b and not c:
            flip = 0
        elif b and c and not a and not d:
            flip = 1
        else:
            return None
        x,y = qs
    else:
        full, pairs = support_masks(len(qs))
        pack = np.packbits(table.ravel() != 0, bitorder='little')
        support = int.from_bytes(pack.tobytes(),'little')
        for i,j,col,opposite in pairs:
            if not support & col or not support & (full ^ col):
                continue
            if not support & opposite:
                flip = 0
            elif not support & (full ^ opposite):
                flip = 1
            else:
                continue
            x,y = qs[i],qs[j]
            break
        else:
            return None
    return (x,y,flip) if rank[x] < rank[y] else (y,x,flip)


def substitute(qs, table, x, y, flip):
    """Restrict x to y XOR flip, keeping the axes in canonical order."""
    i = qs.index(x)
    if flip:
        table = np.flip(table,axis=i)
    if y in qs:
        moved = np.moveaxis(table,(i,qs.index(y)),(-2,-1))
        table = np.diagonal(moved,axis1=-2,axis2=-1)
        axes = [b for b in qs if b not in (x,y)] + [y]
    else:
        axes = [y if b == x else b for b in qs]
    rest = tuple(sorted(axes))
    return rest, table.transpose([axes.index(b) for b in rest])
