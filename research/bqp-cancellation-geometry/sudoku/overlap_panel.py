"""Matched eight-candidate budget on one archived test and 20 external grids."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

from .combined import solve
from .sudoku import search, start
from .sudoku_checks import EXAMPLES, valid


def corpus(folder):
    paths = sorted(folder.glob('*.txt'))
    if len(paths)==1000:
        paths = paths[::50]
    ref = Path(__file__).with_name('external.log').read_text().splitlines()[1:21]
    assert len(paths)==len(ref)==20
    for path,line in zip(paths,ref,strict=True):
        digits = path.read_text().strip()
        assert [path.name,sha256(digits.encode()).hexdigest()]==line.split()[:2]
        yield path.name,tuple(map(int,digits))


def compare(name,grid):
    answer, = search(*start(grid))
    valid(answer,grid)
    hits = Counter()
    for label,covers,sos in [('previous',False,True),('covers',True,False),('both',True,True)]:
        status,solution,trace = solve(grid,covers=covers,sos=sos,attempts=8)
        assert status=='unresolved' or status=='unique' and solution==answer
        if status=='unique':
            hits[label] += 1
        checks = [(t[0],t[1],t[2] if t[0]=='cover' else None)
                  for t in trace if t[0] in ('squares','cover')]
        print(name,label,status,'(rule, candidate, odd terms)',checks,flush=True)
    return hits


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    compare('archive-21',tuple(map(int,EXAMPLES[2])))
    totals = Counter()
    for name,grid in corpus(Path(sys.argv[1])):
        totals.update(compare(name,grid))
    print('Champagne solved out of 20',dict(totals))
