"""When is the one-cell terminal test by itself enough after the global pass?"""
from .map_transfer import grid_case,grid_valid
from .conditional import initial,prefix,finish_one,solve
from .invent_boards import EXAMPLES


def trial(label,grid):
    live,units,al,cells,board = initial(grid)
    live,al,_ = prefix(live,units,al)
    direct = finish_one(live,units,al,cells)
    if direct:
        grid_valid(board(direct[1]),grid)
    r = solve(grid)
    assert r['status']!='unsat'
    if r['status']=='sat':
        grid_valid(r['grid'],grid)
    print(label,'direct binary branch',bool(direct),'combined',r['status'],
          'repairs',sum(bool(b) for a,b,f in r['steps']),
          'refutations',sum(not b for a,b,f in r['steps']),
          'terminal seed',r.get('terminal_seed'),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    for k,indices in [(4,range(6)),(3,[1,2])]:
        for i in indices:
            trial((k,i),grid_case(k,i)[0])
    trial('unique archive case 3',list(map(int,EXAMPLES[2])))
