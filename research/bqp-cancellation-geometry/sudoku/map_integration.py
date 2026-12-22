"""Run the actual extended pipeline on the first grid and graph transfer cases."""
from collections import Counter
from .adaptive import run
from .map_transfer import grid_case,graphs,feasible,grid_valid


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    graph = Counter()
    for p in [40,65]:
        for i in range(12):
            sizes,data = graphs(p,i)
            r = run(dict(sizes=sizes,relations=data,trials=64))
            truth = bool(feasible(sizes,data))
            if r['status']!='unknown':
                assert (r['status']=='sat')==truth
            graph[r['stage'],r['status']] += 1
    print('graphs',dict(graph),flush=True)
    for k in [3,4]:
        boards = Counter()
        for i in range(6):
            grid,_,_ = grid_case(k,i)
            r = run(dict(grid=grid,trials=64,witness=True))
            assert r['status']=='sat'
            grid_valid(r['grid'],grid)
            boards[r['stage']] += 1
        print('grids',k,dict(boards),flush=True)
