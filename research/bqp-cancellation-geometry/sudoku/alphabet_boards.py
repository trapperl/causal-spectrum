"""Keep previous solver results, changes of representation, and probes separate."""
from collections import Counter
from pathlib import Path
import sys

from .alphabets import discover, valid
from .invent_boards import tables, EXAMPLES, corpus, read, valid as check_grid


def panel(label,grids):
    c = Counter()
    for grid in grids:
        n,ids,data = tables(grid)
        sizes = [2]*len(ids)
        report = discover(sizes,data,trials=64)
        stage = report['stage']
        if stage=='events':
            stats = report['events']
            c['tuples'] += stats['tuples']
            c['event names'] += stats['names']
            if stats.get('trials'):
                c['trials'] += stats['trials']
                stage = 'probes'
        assert report['status']!='unsat'
        if report['status']=='sat':
            c[stage] += 1
            ans = report['answer']
            assert valid(sizes,data,ans)
            check_grid(read(n,sum(x for x,i in ids.items() if ans[i])),grid)
        else:
            c['unknown'] += 1
    print(label,dict(c),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    grids = [tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]]
    panel('archive',grids)
    if len(sys.argv)>1:
        panel('Champagne',[g for _,g in corpus(Path(sys.argv[1]))])
