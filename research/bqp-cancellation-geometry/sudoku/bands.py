"""Complete legal full bands by two regular bipartite decompositions."""
from collections import deque
from math import isqrt


def shape(grid):
    n = isqrt(len(grid))
    b = isqrt(n)
    if not n or n*n!=len(grid) or b*b!=n or any(type(x)!=int or not 0<=x<=n for x in grid):
        raise ValueError('expected a flat square-box Sudoku with zero for blanks')
    return n,b


def transpose(g,n):
    return tuple(g[r*n+c] for c in range(n) for r in range(n))


def masks(g,n,b):
    rows,cols,boxes = ([0]*n for _ in range(3))
    for i,x in enumerate(g):
        if x:
            r,c = divmod(i,n)
            a = r//b*b+c//b
            v = 1<<(x-1)
            if (rows[r]|cols[c]|boxes[a])&v:
                return None
            rows[r] |= v
            cols[c] |= v
            boxes[a] |= v
    return rows,cols,boxes


def blank_bands(g,n,b):
    return [i for i in range(b) if not any(g[i*b*n:(i+1)*b*n])]


def matching(adj):
    """Augment one path at a time without recursive calls."""
    left,right = [-1]*len(adj),[-1]*len(adj)
    for root in range(len(adj)):
        queue = deque([root])
        pred = {}
        while queue:
            i = queue.popleft()
            for j in adj[i]:
                if j in pred:
                    continue
                pred[j] = i
                if right[j]<0:
                    while j>=0:
                        i = pred[j]
                        right[j],left[i],j = i,j,left[i]
                    queue.clear()
                    break
                queue.append(right[j])
        if left[root]<0:
            raise ArithmeticError('regular graph has no perfect matching')
    return left


def extend(grid):
    """Return one completion, or two different ones if a row swap is possible."""
    n,b = shape(grid)
    state = masks(grid,n,b)
    if not state:
        return ()
    _,cols,_ = state
    empty = blank_bands(grid,n,b)
    if grid.count(0)!=len(empty)*b*n:
        raise ValueError('each band must be fully filled or completely blank')
    answer = list(grid)
    for step,band in enumerate(empty):
        t = len(empty)-step
        slots = [set() for _ in range(n)]
        for stack in range(b):
            parts = []
            for c in range(stack*b,stack*b+b):
                missing = [d for d in range(n) if not (cols[c]>>d)&1]
                parts.extend(missing[i:i+t] for i in range(0,b*t,t))
            for j,d in enumerate(matching(parts)):
                c = stack*b+j//b
                slots[c].add(d)
                cols[c] |= 1<<d
        for r in range(band*b,band*b+b):
            for c,d in enumerate(matching(slots)):
                answer[r*n+c] = d+1
                slots[c].remove(d)
    first = tuple(answer)
    if not empty or b==1:
        return (first,)
    j = n*b*empty[0]
    answer[j:j+2*n] = answer[j+n:j+2*n]+answer[j:j+n]
    return first,tuple(answer)
