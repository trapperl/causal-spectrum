"""Benchmark every 50th Champagne file by filename. Requires a local corpus directory."""
import sys
from pathlib import Path
from hashlib import sha256
from .sudoku import start, search, read, singles
from .sudoku_checks import valid
from .partners import deduce
from .arithmetic import integers
from collections import Counter

def benchmark(folder,emit):
    files = sorted(folder.glob('*.txt'))
    if len(files)==1000:
        files = files[::50]
    if len(files)!=20:
        raise ValueError('Expected the full 1,000 files or just the 20 selected files')
    if not emit:
        print('filename sha256_of_81_digits singles linear pairs final trials rejected')
    for path in files:
        s = path.read_text().strip()
        assert s.isascii() and s.isdigit()
        grid = tuple(map(int,s))
        assert len(grid)==81
        n,live = start(grid)
        answer, = search(n,live)
        valid(answer,grid)
        simple = singles(n,live)
        linear = integers(n,live,Counter())
        pairs,_ = deduce(grid,limit=0)
        # <= n^3 trials per pass, each productive pass removes a placement.
        cap = (n**3+1)**2
        mask,trials = deduce(grid,limit=cap)
        assert len(trials)<cap
        assert not start(answer)[1] & ~mask
        if read(n,mask):
            assert read(n,mask)==answer
        if emit:
            print(s,''.join(map(str,answer)))
        else:
            print(path.name,sha256(s.encode()).hexdigest(),
                  *(x.bit_count() for x in (simple,linear,pairs,mask)),
                  len(trials),sum(not ok for _,ok in trials),flush=True)

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    benchmark(Path(sys.argv[1]),'--emit' in sys.argv[2:])
