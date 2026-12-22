"""A clue-only Sudoku representation of bipartite matching, with a witness lift."""
from math import isqrt

from . import bands


def augment(adj):
    """Add one universal vertex to each side. Their common edge is the query."""
    n = len(adj)
    return [sorted(set(row)|{n}) for row in adj]+[list(range(n+1))]


def puzzle(adj):
    """Zero-based balanced graph. Each absent edge contributes exactly one clue."""
    m = len(adj)
    if not m or any(type(j)!=int or not 0<=j<m for row in adj for j in row):
        raise ValueError('expected nonempty balanced graph')
    q = 2*m
    side = q*q
    g = [0]*(side*side)
    for r in range(q):
        for j in range(q):
            start = r*side+j*q
            for c in range(1,q):
                g[start+c] = c*q+1+(r+j)%q
            if r<m and j<m and j not in adj[r]:
                g[start] = 2+(r+j)%m
            if r==j and r>=m:
                g[start] = 1
    return tuple(g)


def extract(grid):
    """Recognize this explicit layout and read its graph without the generator."""
    side,q = bands.shape(grid)
    if q%2:
        raise ValueError('expected even box side')
    m = q//2
    adj = [[j for j in range(m) if not grid[i*side+j*q]] for i in range(m)]
    if puzzle(adj)!=tuple(grid):
        raise ValueError('outside the projection family')
    return adj


def lift(perm):
    """Extend any given matching. Rows and the image of each row use zero-based indices."""
    m = len(perm)
    if not m or sorted(perm)!=list(range(m)):
        raise ValueError('expected a permutation')
    q = 2*m
    side = q*q
    rank = [0]*m
    for i,j in enumerate(perm):
        rank[j] = i
    latin = [[0]*q for _ in range(q)]
    for i in range(m):
        for j in range(m):
            a = 2+(i+j)%m
            delta = (rank[j]-i)%m
            b = 1 if not delta else m+1+delta
            if not delta:
                a,b = b,a
            # Permute the bottom rows to put their ones on the prescribed diagonal.
            latin[i][j] = latin[m+perm[i]][m+j] = a
            latin[i][m+j] = latin[m+perm[i]][j] = b
    top = [[latin[r][j] if c==0 else c*q+1+(r+j)%q
            for j in range(q) for c in range(q)] for r in range(q)]
    # Cycle the q columns of each stack as one passes from band to band.
    return tuple(row[j*q+(c+h)%q] for h in range(q) for row in top
                 for j in range(q) for c in range(q))


def solve(grid,edge=None):
    """Decide this family, optionally requiring digit 1 at a graph position."""
    adj = extract(grid)
    if edge is not None:
        i,j = edge
        if not (0<=i<len(adj) and 0<=j<len(adj)):
            raise ValueError('query outside graph')
        adj[i] = [j] if j in adj[i] else []
    try:
        perm = bands.matching(adj)
    except ArithmeticError:
        return None
    return lift(perm)


def project(board):
    """Read the matching from a completed member of the family."""
    side = isqrt(len(board))
    q = isqrt(side)
    m = q//2
    return tuple(next(j for j in range(m) if board[i*side+j*q]==1) for i in range(m))
