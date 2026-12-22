"""Post-development test of learned exclusions. Run python -m sudoku.pair_checks."""
from random import Random
from .sudoku import read, start, search, trial
from .sudoku_checks import EXAMPLES, valid


def learn(grid,keep=True):
    n,live = start(grid)
    stats = dict(inner=0,learned=0,pairs=keep)
    outer = [0]
    ans = trial(n,live,[],outer,learning=stats)
    return ans, (outer[0],stats['inner'],stats['learned'])


def compare():
    print('case live outer inner new_pairs answer')
    for i,s in enumerate(EXAMPLES):
        grid = tuple(map(int,s))
        mask,counts = learn(grid)
        ans = read(9,mask)
        print(i+1,mask.bit_count(),*counts,''.join(map(str,ans)) if ans else 'open',flush=True)
        valid(ans,grid)
        assert search(*start(grid)) == [ans]


def validate():
    rng = Random(4621)
    for i in range(300):
        grid = tuple(rng.choice([0,0,0,0,0,0,0,1,2,3,4]) for _ in range(16))
        ans = search(*start(grid),289)
        result,_ = learn(grid)
        for solution in ans:
            assert not start(solution)[1] & ~result
        if read(4,result):
            assert ans == [read(4,result)]
    print('300 small grids checked for preservation of every completion')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    compare()
    validate()
