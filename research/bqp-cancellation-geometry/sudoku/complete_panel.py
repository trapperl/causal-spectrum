"""Re-run the earlier generated and external grids. No reference enters solve()."""
from collections import Counter
from pathlib import Path
import sys
from .complete import solve
from .overlap_panel import corpus
from .sudoku import search, start
from .sudoku_checks import EXAMPLES, valid


def check(name,grids,seen):
    methods = Counter()
    peak = trials = nodes = 0
    for grid in grids:
        assert grid not in seen
        seen.add(grid)
        report = solve(grid)
        ref, = search(*start(grid))
        valid(ref,grid)
        assert report.status=='unique' and report.solutions==(ref,)
        methods[report.method] += 1
        peak = max(peak,report.peak)
        trials += report.trials
        nodes += report.nodes
    print(name,sum(methods.values()),dict(methods),'peak',peak,'pair trials',trials,
          'fallback nodes',nodes,flush=True)


def digits(rows):
    return [tuple(map(int,x)) for x in rows]


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    seen = set()
    log = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    check('archive',digits(list(EXAMPLES)+[line.split()[-2] for line in log]),seen)
    check('external',[g for name,g in corpus(Path(sys.argv[1]))],seen)
    for filename in sys.argv[2:]:
        rows = Path(filename).read_text().splitlines()
        check(Path(filename).name,digits([s.split()[0] for s in rows]),seen)
    print('distinct boards verified',len(seen))
