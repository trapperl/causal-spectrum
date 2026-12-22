"""Use identical solver settings for all languages. References stay outside solve."""
from collections import Counter
from itertools import product,combinations
from pathlib import Path
from random import Random
import sys
from . import encodings_xor as enc
from .xor_solver import solve
from .sudoku_checks import EXAMPLES,valid
from .sudoku import search,start
from .overlap_panel import corpus


def panel(name,cases):
    totals = Counter()
    for instance,possible,check in cases:
        result = solve(instance.rows,instance.target)
        assert result.status==('sat' if possible else 'unsat')
        if possible:
            assert check(instance.decode(result))
        stats = result.stats
        totals[result.status] += 1
        totals['without splits'] += int(not stats.get('splits'))
        totals['splits'] += stats.get('splits',0)
        totals['max depth'] = max(totals['max depth'],stats['depth'] if stats else 0)
    print(name,dict(totals),flush=True)


def sudoku(grids):
    for g in grids:
        ref, = search(*start(g))
        valid(ref,g)
        yield enc.sudoku(g),True,lambda a:a==ref


def clauses():
    rng = Random(3324)
    for _ in range(120):
        n = rng.randint(3,7)
        cs = [tuple(i*rng.choice((-1,1)) for i in rng.sample(range(1,n+1),3))
              for _ in range(rng.randint(1,7*n))]
        def check(a):
            return all(any(a[abs(i)-1]==(i>0) for i in c) for c in cs)
        yield enc.sat3(n,cs),any(check(a) for a in product(range(2),repeat=n)),check


def graphs():
    rng = Random(1516)
    for _ in range(120):
        n = rng.randrange(4,9)
        p = rng.uniform(.2,.95)
        edges = [e for e in combinations(range(n),2) if rng.random()<p]
        def check(a):
            return all(a[i]!=a[j] for i,j in edges)
        yield enc.coloring(n,edges),any(check(a) for a in product(range(3),repeat=n)),check


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    panel('Sudoku archive',sudoku(tuple(map(int,s)) for s in
          list(EXAMPLES)+[line.split()[-2] for line in fresh]))
    if len(sys.argv)>1:
        panel('Sudoku external',sudoku(g for name,g in corpus(Path(sys.argv[1]))))
    panel('3-colorability',graphs())
    panel('3-SAT',clauses())
