"""Check the integrated no-search mode and a larger out-of-panel comparison."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
import sys
from .encodings_xor import coloring
from .xor_panel import EXAMPLES, corpus, sudoku, graphs, clauses
from .universal import enhanced
from .postpone import discover


def compare(name,cases):
    counts = Counter()
    for p,truth,check in cases:
        r = enhanced(p.rows,p.target,search=False)
        if r.status!='unknown':
            assert r.status==('sat' if truth else 'unsat')
            if truth:
                assert check(p.decode(r))
            counts[r.stats['stage']] += 1
        else:
            counts['unknown'] += 1
    print(name,dict(counts),flush=True)


def larger():
    # Exhaust all colorings up to color permutation by backtracking.
    rng = Random(432809)
    counts = Counter()
    for _ in range(80):
        n = 14
        edges = [e for e in combinations(range(n),2) if rng.random()<.3]
        earlier = [[i for i,j in edges if j==v] for v in range(n)]
        def witness(prefix):
            if len(prefix)==n:
                return True
            blocked = {prefix[i] for i in earlier[len(prefix)]}
            return any(witness(prefix+(c,)) for c in range(min(3,max(prefix,default=-1)+2))
                       if c not in blocked)
        truth = witness(())
        p = coloring(n,edges)
        r = discover(p.rows,p.target,cycle_width=3)
        if r.status!='unknown':
            assert r.status==('sat' if truth else 'unsat')
            if truth:
                assignment = p.decode(r)
                assert all(assignment[i]!=assignment[j] for i,j in edges)
        counts[('sat' if truth else 'unsat',r.status)] += 1
    print('14-vertex graphs, discovery alone (truth, returned)',dict(counts),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    if '--larger' in sys.argv:
        larger()
    else:
        fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
        grids = [tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]]
        if len(sys.argv)>1:
            grids.extend(g for name,g in corpus(Path(sys.argv[1])))
        compare('Sudoku',sudoku(grids))
        compare('3-colorability',graphs())
        compare('3-SAT',clauses())
