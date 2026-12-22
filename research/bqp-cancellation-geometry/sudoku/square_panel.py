"""Archived and independent ordinary grids. No recursive fallback in the measured pass."""
from collections import Counter
from pathlib import Path
import sys
from .combined import solve
from .sudoku_checks import EXAMPLES, valid
from .sudoku import start, search


def panel(rows,label):
    totals = Counter()
    for name,grid in rows:
        answer, = search(*start(grid))
        valid(answer,grid)
        status,solution,log = solve(grid)
        assert status=='unresolved' or status=='unique' and solution==answer
        proofs = [entry[1] for entry in log if entry[0]=='squares']
        misses = sum(entry[0]=='unknown' for entry in log)
        key = 'stalled' if status=='unresolved' else 'squares' if proofs else 'earlier'
        totals[key] += 1
        if proofs or misses or key=='stalled':
            print(name,key,'rejected',proofs,'unknown',misses,flush=True)
        if key=='stalled':
            for opts in (dict(fallback=True),dict(attempts=24)):
                outcome,answer2,trace = solve(grid,**opts)
                assert outcome=='unresolved' or outcome=='unique' and answer2==answer
                print('follow-up',name,opts,outcome,trace,flush=True)
    print(label,dict(totals),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    if len(sys.argv)==1:
        fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
        panel([(i,tuple(map(int,s))) for i,s in enumerate(list(EXAMPLES)+
                [line.split()[-2] for line in fresh],1)],'archive')
    else:
        files = sorted(Path(sys.argv[1]).glob('*.txt'))
        if len(files)==1000:
            files = files[::50]
        assert len(files)==20
        from hashlib import sha256
        ref = Path(__file__).with_name('external.log').read_text().splitlines()[1:21]
        corpus = []
        for path,line in zip(files,ref,strict=True):
            s = path.read_text().strip()
            assert [path.name,sha256(s.encode()).hexdigest()]==line.split()[:2]
            corpus.append((path.name,tuple(map(int,s))))
        panel(corpus,'Champagne')
