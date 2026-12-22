"""Measure earlier one-level probes separately, with postponement disabled."""
from collections import Counter
from pathlib import Path
import sys
from .xor_panel import EXAMPLES, corpus, sudoku
from .postpone import discover


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    grids = [tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]]
    if len(sys.argv)>1:
        grids.extend(g for name,g in corpus(Path(sys.argv[1])))
    stats = Counter()
    for i,(p,_,check) in enumerate(sudoku(grids)):
        result = discover(p.rows,p.target,drop=False,trials=64)
        assert result.status!='unsat'
        if result.status=='sat':
            assert check(p.decode(result))
        stats[result.status] += 1
        if result.stats.get('trials'):
            print(i,result.status,result.stats,flush=True)
    print(dict(stats))
