"""Matched comparisons, all on the same binary compilation and postponement pass."""
from collections import Counter
from pathlib import Path
import sys
from .xor_panel import graphs, clauses, sudoku, EXAMPLES, corpus
from .transforms import transform


def panel(name,cases,modes):
    c = Counter()
    for p,truth,check in cases:
        counts = []
        c['total'] += 1
        for label,sw,rp in modes:
            r = transform(p.rows,p.target,swaps=sw,repairs=rp)
            if r.status!='unknown':
                assert r.status==('sat' if truth else 'unsat')
                if truth:
                    assert check(p.decode(r))
                c[label] += 1
            counts.append(int(r.status!='unknown'))
            for k in ('swap','repair'):
                if r.stats.get(k):
                    c[label+' used '+k] += 1
        c['outcomes '+''.join(map(str,counts))] += 1
    print(name,dict(c),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    modes = [('base',False,False),('swaps',True,False),('repairs',False,True),('both',True,True)]
    if '--small' in sys.argv:
        panel('3-coloring',graphs(),modes)
        panel('3-SAT',clauses(),modes)
    else:
        fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
        grids = [tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]]
        if len(sys.argv)>1:
            grids.extend(g for name,g in corpus(Path(sys.argv[1])))
        panel('Sudoku',sudoku(grids),[modes[0],modes[-1]])
