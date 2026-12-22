"""Forget physical slots inside a single occupied band, then restore the grid."""
from collections import defaultdict

from . import bands,margin_folding as mf


def compress(grid,n,b,band):
    start = n*b*band
    holes = defaultdict(list)
    rows = [set() for _ in range(b)]
    boxes = [set() for _ in range(b)]
    for p in range(start,start+n*b):
        i,c = divmod(p-start,n)
        j = c//b
        d = grid[p]
        if d:
            rows[i].add(d)
            boxes[j].add(d)
        else:
            holes[i,j].append(p)
    g = {}
    for (i,j),slots in holes.items():
        mf.edge(g,(0,i),(1,j),len(slots))
    for axis,seen in enumerate((rows,boxes)):
        for i,values in enumerate(seen):
            for d in range(1,n+1):
                if d not in values:
                    mf.edge(g,(axis,i),(2,d),1)
    return g,holes


def solve(grid,*,rotations=True,profiles=True):
    """Return status, two witnesses where possible, and projection statistics."""
    n,b = bands.shape(grid)
    if not bands.masks(grid,n,b):
        return 'unsat',(),dict(rule='conflict')
    if b==1:
        return 'unknown',(),{}
    for flip in (False,True):
        oriented = bands.transpose(grid,n) if flip else grid
        active = sorted(set(range(b))-set(bands.blank_bands(oriented,n,b)))
        if len(active)!=1:
            continue
        g,slots = compress(oriented,n,b,active[0])
        status,table,info = mf.discover(g,rotations=rotations,profiles=profiles)
        info.update(transposed=flip,band=active[0],holes=sum(map(len,slots.values())))
        if status=='unknown':
            continue
        if status=='unsat':
            return status,(),info
        top = list(oriented)
        for ((_,i),(_,j),(_,d)),count in table.items():
            if count!=1:
                raise ArithmeticError('duplicated symbol')
            top[slots[i,j].pop()] = d
        # A full band tiles the board by cycling the columns inside each stack.
        offset = active[0]*b*n
        rows = [top[p:p+n] for p in range(offset,offset+b*n,n)]
        first = tuple(row[j*b+(c+h-active[0])%b] for h in range(b) for row in rows
                      for j in range(b) for c in range(b))
        p = ((active[0]+1)%b)*b*n
        other = first[:p]+first[p+n:p+2*n]+first[p:p+n]+first[p+2*n:]
        answers = (first,other)
        if flip:
            answers = tuple(bands.transpose(a,n) for a in answers)
        if any(0 in a or not bands.masks(a,n,b) or any(x and x!=y for x,y in zip(grid,a))
               for a in answers):
            raise ArithmeticError('invalid reconstruction')
        return status,answers,info
    return 'unknown',(),{}
