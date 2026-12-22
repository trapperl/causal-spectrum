"""Replay certified moves. Enumeration runs only in the independent audit."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
from random import Random

from .conditional import initial,prefix,split,close,bitlist,solve
from .map_checks import covers
from .map_transfer import grid_case,grid_valid
from .alphabets import events
from .invent_boards import tables


def replay(record,count=False):
    """No calls to conditional map discovery. Recheck every supported pair."""
    grid = record['input']
    live,units,rel,cells,board = initial(grid)
    live,rel,num = prefix(live,units,rel)
    assert num==record['global_maps']
    if count:
        solutions = set(covers(live,units,rel))
        assert len(solutions)==198
        for sol in solutions:
            grid_valid(board(sol),grid)
        print('removed target before affected distinct_images after checked_pairs')
    def event(i):
        assert type(i)==int and 1<=i<=len(grid)**2
        return 1<<(i-1)
    for src,dst,changes in record['steps']:
        a,b = event(src),event(dst)
        active,pending,current,owner = split(live,units,rel,cells)
        assert a in owner and b in owner and a!=b and owner[a]==owner[b]
        mask,al = close(current[a],pending,current)
        assert mask&a
        f = {x:x for x in bitlist(mask)}
        seen = set()
        for i,j in changes:
            x,y = event(i),event(j)
            assert x in f and x not in seen and y in owner and owner[x]==owner[y]
            f[x] = y
            seen.add(x)
        assert f[a]==b
        pairs = 0
        for x,y in combinations(f,2):
            if al[x]&y:
                assert rel[f[x]]&f[y]
                pairs += 1
        if count:
            affected = {s for s in solutions if s&a}
            remaining = solutions-affected
            outputs = set()
            for sol in affected:
                assert not sol&active&~mask
                moved = (sol & ~active) | sum(f[x] for x in bitlist(sol&active))
                assert moved in remaining and moved&b
                outputs.add(moved)
            assert len(outputs)>=2
            print(src,dst,len(solutions),len(affected),len(outputs),len(remaining),pairs)
            solutions = remaining
        live,rel = close(live^a,units,rel)
        assert live
        if count:
            assert set(covers(live,units,rel))==solutions
    assert all(1<=(g&live).bit_count()<=2 for g in cells)
    grid_valid(record['grid'],grid)
    if count:
        assert len(solutions)==2
        assert tuple(record['grid']) in {board(s) for s in solutions}
        print('terminal covers',len(solutions),'two-option cells',
              sum((g&live).bit_count()==2 for g in cells))


def certificate():
    record = json.loads(Path(__file__).with_name('conditional_198.json').read_text())
    grid,ids,data = grid_case(4,0)
    assert record['input']==grid
    old,groups,al,*_ = events([2]*len(ids),data)
    live,units,rel,*_ = initial(grid)
    assert (live,units,rel)==(old,groups,al)
    replay(record)
    altered = json.loads(json.dumps(record))
    altered['steps'][0][2].remove([132,127])
    try:
        replay(altered)
    except AssertionError:
        pass
    else:
        raise AssertionError('accepted a damaged certificate')
    assert json.loads(json.dumps(solve(grid)))=={k:v for k,v in record.items() if k!='input'}
    replay(record,count=True)


def small():
    rng = Random(15842)
    full = list(covers(*initial([0]*16)[:3]))
    decode = initial([0]*16)[4]
    boards = [decode(sol) for sol in full]
    assert len(set(boards))==288
    stats = Counter()
    for i in range(400):
        base = rng.choice(boards)
        grid = [d if rng.random()<.32 else 0 for d in base]
        if i%2:
            grid[rng.randrange(16)] = rng.randint(1,4)
        truth = {b for b in boards if all(not d or d==v for d,v in zip(grid,b))}
        r = solve(grid,finish=False)
        if r['status']=='unknown':
            print('before one-cell finish',''.join(map(str,grid)),'original solutions',len(truth))
            r = solve(grid)
            stats['finished_by_seed'] += int('terminal_seed' in r)
        stats[r['status']] += 1
        if r['status']=='sat':
            assert r['grid'] in truth
        elif r['status']=='unsat':
            assert not truth
    print('400 small grids',dict(stats))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    certificate()
    grid = list(map(int,'0200000003100000'))
    live,units,rel,cells,board = initial(grid)
    live,rel,_ = prefix(live,units,rel)
    r = solve(grid)
    assert len(r['steps'])==1
    live,rel = close(live^(1<<(r['steps'][0][0]-1)),units,rel)
    assert len(set(covers(live,units,rel)))==3
    seed = 1<<(r['terminal_seed']-1)
    mask,_ = close(rel[seed],units,rel)
    assert mask and max((g&mask).bit_count() for g in cells)<=2
    grid_valid(r['grid'],grid)
    print('three-cover terminal',r['terminal_seed'],'max choices',max((g&mask).bit_count() for g in cells))
    small()
