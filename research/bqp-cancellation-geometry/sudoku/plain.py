"""Compare two levels of candidate trials using only single choices."""
from .sudoku import singles, trial, structure, bitlist, start, read, search
from .sudoku_checks import EXAMPLES


def test(grid):
    n,live = start(grid)
    groups,conflicts = structure(n)
    inner = [0]
    outer = 0
    def plain(v):
        return trial(n,v,[],inner,products=False)
    live = plain(live)
    while live and not read(n,live):
        units = sorted((u for g in groups if (u:=g&live).bit_count()>1),key=int.bit_count)
        seen = 0
        removed = False
        for unit in units:
            for x in bitlist(unit & ~seen):
                seen |= x
                outer += 1
                if not plain(live & ~(conflicts[x.bit_length()-1]^x)):
                    live = plain(live ^ x)
                    removed = True
                    break
            if removed:
                break
        if not removed:
            break
    return live,outer,inner[0]


if __name__ == '__main__':
    print('case candidates outer inner')
    for i,s in enumerate(EXAMPLES):
        grid = tuple(map(int,s))
        mask,outer,inner = test(grid)
        ref, = search(*start(grid))
        assert start(ref)[1]&~mask==0
        print(i+1,mask.bit_count(),outer,inner,flush=True)
