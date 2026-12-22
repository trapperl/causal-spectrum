"""Apply the same learner to exact-one tables. No pair or trial preprocessing."""
from collections import Counter
from pathlib import Path
import sys
from .invent import solve
from .invent_transfer import check_freeze
from .sudoku import structure, start, bitlist, read
from .sudoku_checks import EXAMPLES, valid
from .overlap_panel import corpus


def tables(grid):
    n,live = start(grid)
    groups,_ = structure(n)
    ids = {x:i for i,x in enumerate(bitlist(live))}
    relations = []
    for g in groups:
        scope = tuple(ids[x] for x in bitlist(g & live))
        rows = [tuple(int(i==j) for j in range(len(scope))) for i in range(len(scope))]
        relations.append((scope,rows))
    return n,ids,relations


def test(name,grids):
    c = Counter()
    for grid in grids:
        n,ids,relations = tables(grid)
        for degree in (1,2):
            status,ans,stats = solve([2]*len(ids),relations,degree=degree)
            c[degree,status] += 1
            assert status!='unsat'
            if status=='sat':
                board = read(n,sum(x for x,i in ids.items() if ans[i]))
                valid(board,grid)
    print(name,dict(c),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    check_freeze()
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    grids = [tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]]
    test('archive',grids)
    if len(sys.argv)>1:
        test('Champagne',[g for _,g in corpus(Path(sys.argv[1]))])
    test('blank 9x9',[(0,)*81])
