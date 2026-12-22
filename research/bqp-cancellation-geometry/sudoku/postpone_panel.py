"""Paired comparison on the existing panel. The original solver runs first."""
from collections import Counter
from pathlib import Path
import sys
from .xor_panel import graphs, clauses, sudoku, EXAMPLES, corpus
from .xor_solver import solve
from .postpone import discover


def panel(name,cases):
    c = Counter()
    for p,truth,check in cases:
        c['total'] += 1
        base = solve(p.rows,p.target,search=False)
        binary = discover(p.rows,p.target,drop=False)
        full = discover(p.rows,p.target)
        for label,r in [('original',base),('pairs',binary),('postpone',full)]:
            if r.status!='unknown':
                assert r.status==('sat' if truth else 'unsat')
                if truth:
                    assert check(p.decode(r))
                c[label] += 1
        if base.status=='unknown' and full.status!='unknown':
            c['new via pairs' if binary.status!='unknown' else 'new via postponement'] += 1
        c['combined'] += base.status!='unknown' or full.status!='unknown'
        if full.status!='unknown' and full.stats.get('joint'):
            c['used joint'] += 1
    print(name,dict(c),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    panel('3-colorability',graphs())
    panel('3-SAT',clauses())
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    panel('archive',sudoku(tuple(map(int,s)) for s in
          list(EXAMPLES)+[line.split()[-2] for line in fresh]))
    if len(sys.argv)>1:
        panel('Champagne',sudoku(g for name,g in corpus(Path(sys.argv[1]))))
