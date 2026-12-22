"""Compare one level of candidate trials, with and without keeping excluded pairs."""
from pathlib import Path
from .sudoku import start, reduce_grid, read, trial, search
from .pair_checks import learn
from .sudoku_checks import EXAMPLES


def run():
    new = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    print('set index plain one_without one_with two_without two_with inner_without inner_with')
    for name,inputs in [('first',EXAMPLES),('fresh',[s.split()[-2] for s in new])]:
        for i,line in enumerate(inputs):
            g = tuple(map(int,line))
            counts = []
            for keep in (False,True):
                counters = dict(inner=0,learned=0,pairs=keep)
                result = reduce_grid(*start(g),[],counters)
                counts.append(result.bit_count())
                if name == 'fresh' and read(9,result):
                    assert ''.join(map(str,read(9,result))) == new[i].split()[-1]
            base = trial(*start(g),[],[0],products=False)
            full = [learn(g,keep) for keep in (False,True)]
            ref, = search(*start(g))
            for mask,cost in full:
                assert read(9,mask)==ref
            print(name,i+1,base.bit_count(),*counts,*(v.bit_count() for v,c in full),
                  *(c[1] for v,c in full),flush=True)


if __name__ == '__main__':
    run()
