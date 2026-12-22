"""Sudokus containing independent blank 4x4 grids with interleaved coordinates."""
from . import trellis
from .sudoku_checks import valid


def board(b):
    if b<2 or b&(b-1):
        raise ValueError('box side must be a power of two >= 2')
    n = b*b
    grid = []
    for r in range(n):
        band,i = divmod(r,b)
        for c in range(n):
            stack,j = divmod(c,b)
            u,v = i^stack,band^j
            grid.append(0 if max(u,v)<2 else 1+b*u+v)
    return tuple(grid)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for b in (2,4,8,16):
        n = b*b
        g = board(b)
        t = trellis.count(g)
        assert t.binary==0 and t.layers==4*n
        assert t.count==288**(n//4) and len(set(t.solutions))==2
        assert t.width==9 and t.peak==336
        for sol in t.solutions:
            valid(sol,g)
        print('side',n,'four-choice cells',t.layers,'count',t.count,
              'width',t.width,'peak',t.peak,'states',t.states,flush=True)
