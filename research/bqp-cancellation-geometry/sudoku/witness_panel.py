"""Try a single unverified choice path on the familiar unique grid panel."""
from collections import Counter
from pathlib import Path
import sys

from .invent_boards import tables,EXAMPLES,corpus,valid,read
from .map_witness import construct

def check(name,boards):
    counts = Counter()
    for grid in boards:
        n,ids,data = tables(grid)
        verdict,x,stats = construct([2]*len(ids),data)
        assert verdict!='unsat'
        if verdict=='sat':
            valid(read(n,sum(b for b,i in ids.items() if x[i])),grid)
        elif not counts['unknown']:
            print(name,'first failure',''.join(map(str,grid)),stats,flush=True)
        counts[verdict] += 1
    print(name,dict(counts),flush=True)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    check('archive',[tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]])
    check('Champagne',[g for _,g in corpus(Path(sys.argv[1]))])
