"""Compare witness construction with and without certified reductions first."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from .map_transfer import stream,grid_case,grid_valid,tables,read
from .map_witness import construct


def trade(k,index):
    rng = stream('trade',k,index)
    grid = [(3*r+r//3+c)%9+1 for r in range(9) for c in range(9)]
    def units(i):
        r,c = divmod(i,9)
        return {r,9+c,18+(r//3)*3+c//3}
    for _ in range(40):
        a,b = rng.sample(range(1,10),2)
        cells = [i for i,d in enumerate(grid) if d in (a,b)]
        todo = [rng.choice(cells)]
        seen = set(todo)
        while todo:
            i = todo.pop()
            for j in cells:
                if j not in seen and units(i)&units(j):
                    todo.append(j)
                    seen.add(j)
        for i in seen:
            grid[i] = a+b-grid[i]
        grid_valid(grid,[0]*81)
    missing = rng.sample(range(1,10),k)
    grid = [0 if d in missing else d for d in grid]
    return grid,*tables(grid)[1:]


def trial(name,cases):
    scores = Counter()
    for k,i,(grid,ids,data) in cases:
        line = []
        for tag,maps,bundles in [('single',False,False),('after',True,False),('classes',True,True)]:
            status,x,stats = construct([2]*len(ids),data,maps=maps,bundles=bundles)
            assert status!='unsat'
            if status=='sat':
                grid_valid(read(9,sum(b for b,j in ids.items() if x[j])),grid)
            scores[tag] += int(status=='sat')
            line.append((tag,status,stats.get('choices',0),stats.get('maps',0)))
        print(name,k,i,''.join(map(str,grid)),line,flush=True)
    print('TOTAL',name,dict(scores),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    root = Path(__file__).parent
    for line in (root/'witness.sha256').read_text().splitlines():
        code,path = line.split()
        assert sha256((root/Path(path).name).read_bytes()).hexdigest()==code
    for make in [grid_case,trade]:
        trial(make.__name__,((k,i,make(k,i)) for k in [4,5] for i in range(100,103)))
    trial('development',((k,i,grid_case(k,i)) for k in [3,4] for i in range(6)))
