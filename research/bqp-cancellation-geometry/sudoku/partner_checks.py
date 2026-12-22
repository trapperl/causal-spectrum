"""Regressions and generated boards for independent browser-engine checks."""
from pathlib import Path
from random import Random
from .sudoku import start, search, read, singles
from .sudoku_checks import EXAMPLES, valid
from .partners import deduce, support
from .fresh import draw


def archive():
    fresh = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    cases = list(EXAMPLES)+[s.split()[-2] for s in fresh]
    direct = done = 0
    for i,s in enumerate(cases,1):
        g = tuple(map(int,s))
        ans, = search(*start(g))
        valid(ans,g)
        base,_ = support(*start(g))
        mask,trials = deduce(g)
        assert read(9,mask)==ans
        direct += int(read(9,base)==ans)
        done += 1
        if trials:
            print('Archive',i,'trials (zero-based candidate, remains possible)',trials)
    print('Singles + pair support',direct,'integer + support + trials',done)
    assert (direct,done)==(56,57)


def small():
    rng = Random(1849)
    full = search(*start((0,)*16),limit=289)
    assert len(full)==288
    for i in range(300):
        grid = [x if rng.randrange(4)==0 else 0 for x in rng.choice(full)]
        if i%2:
            grid[rng.randrange(16)] = rng.randrange(1,5)
        mask,_ = deduce(grid,limit=4)
        expected = [b for b in full if all(not v or b[j]==v for j,v in enumerate(grid))]
        for ans in expected:
            assert start(ans)[1] & ~mask == 0
        if read(4,mask):
            assert expected==[read(4,mask)]
    print('300 partial 4x4 checks against all 288 boards passed')


def cost(n,mask):
    from .sudoku import bitlist, structure
    mask=singles(n,mask)
    if not mask or read(n,mask):
        return 0
    gs,cs=structure(n)
    g=min((g&mask for g in gs if (g&mask).bit_count()>1),key=int.bit_count)
    return 1+sum(cost(n,mask & ~(cs[x.bit_length()-1]^x)) for x in bitlist(g))


def generate(seed,count,top=0):
    rng = Random(seed)
    samples = []
    for _ in range(count):
        g,a = draw(rng)
        assert search(*start(g))==[a]
        samples.append((cost(*start(g)) if top else 0,''.join(map(str,g)),''.join(map(str,a))))
    assert len(set(s for _,s,_ in samples))==count
    if top:
        samples = sorted(samples,reverse=True)[:top]
    for _,s,a in samples:
        print(s,a)


def relabel():
    rng = Random(928351)
    g = tuple(map(int,EXAMPLES[2]))
    a, = search(*start(g))
    def perm(n):
        return rng.sample(range(n),n)
    def axis():
        return [3*b+i for b in perm(3) for i in perm(3)]
    for _ in range(100):
        rows,cols = axis(),axis()
        digits = [0]+[x+1 for x in perm(9)]
        swap = rng.randrange(2)
        def transform(grid):
            return ''.join(str(digits[grid[c*9+r if swap else r*9+c]]) for r in rows for c in cols)
        print(transform(g),transform(a))


if __name__=='__main__':
    import sys
    if not __debug__:
        raise RuntimeError('enable assertions')
    if sys.argv[1:]==['new']:
        generate(613947,200)
    elif sys.argv[1:]==['relabel']:
        relabel()
    elif sys.argv[1:]==['all']:
        generate(924818,1000)
    elif sys.argv[1:]==['stress']:
        generate(924818,1000,40)
    else:
        archive()
        small()
