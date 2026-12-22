"""Replay the shuffled Sudoku examples. Use --large for the original obstruction."""
from collections import defaultdict
from pathlib import Path
import json
import sys

from . import balance,borrow,focus,tight
from .capacity import scramble
from .phase_family import board,polarity
from .focus_family import attached,weave


def run(name,graph,k,seed,write):
    path = Path(__file__).with_name('focus_'+name+'.json')
    args,truth = scramble(board(graph,k),seed)
    print(name,'rows',graph[0],'edges',len(graph[1]),'blanks',len(truth))
    def check(eqs):
        assert not tight.deductions(eqs)[0]
        return borrow.signed(eqs,engine=focus.solve)
    answer,joined,certs = balance.strip(*args,deduce=check)
    assert len(certs)==1 and 'focus' in certs[0][1]
    saved = json.dumps(certs[0],separators=(',',':'))+'\n'
    guard,record = json.loads(saved if write else path.read_text())
    assert borrow.replay_guard(tuple(joined.values()),guard,record)==('unsat',None)
    holes,rows,cols = args
    assert answer==truth and answer.keys()==holes
    left,right = defaultdict(set),defaultdict(set)
    for (i,j),v in answer.items():
        assert v not in left[i] and v not in right[j]
        left[i].add(v)
        right[j].add(v)
    assert left==rows and right==cols
    if write:
        path.write_text(saved)
    print(name,'grouping fixed 0, selected',len(record['focus']['subset']),
          'rows, proof replayed, verified digits',len(answer))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    write = '--write' in sys.argv
    run('weave',weave(polarity(17)),3,738,write)
    if '--large' in sys.argv:
        run('attached',attached(),4,1137,write)
