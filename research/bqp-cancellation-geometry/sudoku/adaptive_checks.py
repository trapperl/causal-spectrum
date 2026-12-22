"""End-to-end replay and a limit where a symmetry-based solver succeeds."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

from .adaptive import solve,run
from .alphabet_transfer import make
from .semantic_transfer import seed,disguise
from .invent_transfer import previous
from .invent_boards import EXAMPLES,corpus,valid


def replay():
    counts = Counter()
    for n in (7,11):
        for q in (3,4,5):
            for sizes,data,code,truth in make(n,q):
                r = solve(sizes,data)
                assert r['status']==truth
                counts['first',r['stage']] += 1
        for sizes,data,code,truth in make(n,3,seed()):
            r = solve(*disguise(sizes,data,code))
            assert r['status']==truth
            counts['mixed',r['stage']] += 1
    print('transfer',dict(counts),flush=True)
    triangle = [(p,[(i,j) for i in range(3) for j in range(3) if i!=j])
                for p in combinations(range(3),2)]
    r = solve([3]*3,triangle,trials=64,maps=False)
    status,x = previous([3]*3,triangle)
    assert status=='sat' and len(set(x))==3
    print('triangle',r['status'],'earlier pipeline',status,x,flush=True)


def boards(grids):
    counts = Counter()
    for grid in grids:
        r = run(dict(grid=grid,trials=64))
        assert r['status']!='unsat'
        if r['status']=='sat':
            valid(r['grid'],grid)
        counts[r['stage'],r['status']] += 1
    print('boards',dict(counts),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    replay()
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    cases = [tuple(map(int,s)) for s in list(EXAMPLES)+[line.split()[-2] for line in fresh]]
    if len(sys.argv)>1:
        cases.extend(g for _,g in corpus(Path(sys.argv[1])))
    boards(cases)
