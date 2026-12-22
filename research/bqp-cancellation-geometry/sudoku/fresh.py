"""Generate 50 new 9x9 boards after development and retain every result."""
from random import Random
from .sudoku import search, start, singles, structure, read, bitlist
from .sudoku_checks import valid
from .pair_checks import learn


def draw(rng):
    groups,conflicts = structure(9)

    def fill(live):
        live = singles(9,live)
        if not live:
            return
        if read(9,live):
            return list(read(9,live))
        g = min((v for g in groups if (v:=g&live).bit_count()>1),key=int.bit_count)
        bits = list(bitlist(g))
        rng.shuffle(bits)
        for x in bits:
            ans = fill(live & ~(conflicts[x.bit_length()-1] ^ x))
            if ans:
                return ans

    grid = fill((1 << 729)-1)
    answer = tuple(grid)
    order = list(range(81))
    rng.shuffle(order)
    for i in order:
        old,grid[i] = grid[i],0
        if len(search(*start(grid)))!=1:
            grid[i] = old
    return grid,answer


def run():
    rng = Random(817302)
    panel = [draw(rng) for _ in range(50)]
    assert len({tuple(g) for g,_ in panel}) == len(panel)
    print('case clues singles left outer inner pair_additions puzzle reference',flush=True)
    for i,(grid,answer) in enumerate(panel):
        valid(answer,grid)
        assert search(*start(grid))==[answer]
        simple = singles(*start(grid))
        mask,counts = learn(grid)
        assert not start(answer)[1] & ~mask
        if read(9,mask):
            assert read(9,mask)==answer
        print(i+1,sum(bool(x) for x in grid),simple.bit_count(),mask.bit_count(),
              *counts,''.join(map(str,grid)),''.join(map(str,answer)),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
