"""Run the public discovery pipeline on the existing unique board panel."""
from collections import Counter
from pathlib import Path
import sys
from .invent_boards import tables, EXAMPLES, corpus, valid, read
from .invent_engine import decide
from .invent_second import setup


def panel(label,grids):
    c = Counter()
    for g in grids:
        n,ids,relations = tables(g)
        r = decide([2]*len(ids),relations)
        assert r['status']!='unsat'
        c[r['status']] += 1
        if r['status']=='sat':
            c['stage '+str(len(r['trace']))] += 1
            board = read(n,sum(x for x,i in ids.items() if r['answer'][i]))
            valid(board,g)
    print(label,dict(c),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    next(setup())
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    panel('archive',[tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]])
    if len(sys.argv)>1:
        panel('Champagne',[g for _,g in corpus(Path(sys.argv[1]))])
