"""Run from parent with python -m sudoku.lift_panel."""
from collections import Counter
from pathlib import Path

from .arithmetic import integers
from .lift import close
from .sudoku import singles, start, search, read
from .sudoku_checks import EXAMPLES, valid


def panel():
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    total = Counter()
    for name,lines in [('first', EXAMPLES), ('fresh',[s.split()[-2] for s in fresh])]:
        print('set id singles linear quadratic_constants quadratic_integer rounds (length,period):count')
        for i,s in enumerate(lines,1):
            grid = tuple(map(int,s))
            n,live = start(grid)
            answer, = search(n,live)
            valid(answer,grid)
            if name=='fresh':
                assert ''.join(map(str,answer)) == fresh[i-1].split()[-1]
            one = singles(n,live)
            linear = integers(n,live,Counter())
            full,log = close(n,live)
            # With no period >1 moves, the trajectories coincide round for round.
            const = close(n,live,fixed_only=True)[0] if any(
                g>1 for _,counts in log for _,g in counts) else full
            masks = [one,linear,const,full]
            for label,m in zip(('singles','linear','constants','full'),masks):
                assert m & start(answer)[1] == start(answer)[1]
                total[label] += int(read(n,m)==answer)
            print(name,i,*(v.bit_count() for v in masks),log,flush=True)
    print('Solved',dict(total))

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    panel()
