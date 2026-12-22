"""Check discovery, conditional extension, failure cases and compressed grids."""
from collections import Counter,defaultdict
from copy import deepcopy
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

from . import balance,borrow,phases,tight
from .borrow_checks import shuffle
from .capacity import scramble
from .conditional import initial,close,solve
from .local_maps import network
from .map_checks import covers
from .phase_family import board,frozen,sparse_frozen,odd_bridge,petersen,polarity
from .sudoku_checks import EXAMPLES,valid


def solutions(rows,bad):
    return {z for z in product(*rows) if borrow.valid(rows,bad,z)}


def rejects(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError('invalid certificate accepted')


def small():
    rng = Random(1517)
    hits = Counter()
    for it in range(240):
        k = 3+it%2
        n = rng.randrange(3,7)
        edges = [(i,rng.randrange(i)) for i in range(1,n)]
        edges += [(i,j) for i,j in combinations(range(n),2)
                  if (j,i) not in edges and rng.random()<.31]
        rows,bad,_ = shuffle((n,edges),k,10+it)
        if it%3==0:
            # An extra internal conflict or a twisted matching must not
            # survive an unjustified alignment of names.
            a,b = rng.sample(range(n),2)
            x,y = rng.choice(rows[a]),rng.choice(rows[b])
            bad[x].add(y)
            bad[y].add(x)
        truth = solutions(rows,bad)
        status,x,cert = phases.solve(rows,bad)
        assert (status,x)==phases.replay(rows,bad,cert)
        hits[status] += 1
        if status=='sat':
            assert x in truth
        if status=='unsat':
            assert not truth
        maps = cert['phase'].get('maps')
        if maps:
            hits['mapped'] += 1
            sub,keep,lift = phases.project(rows,bad,maps)
            targets = solutions(sub,bad)
            assert targets=={tuple(z[i] for i in keep) for z in truth}
            for z in targets:
                full = lift(z)
                assert full in truth and tuple(full[i] for i in keep)==z
    print('240 small networks checked exhaustively',dict(hits))


def boundary():
    # A separate binary row talks to both anchors by nonmatching links.
    rows,bad,_ = shuffle(petersen(),4,401)
    ids,t,g,p = next(phases.regions(rows,bad))
    i,j = phases.edge(g,p)
    x,y = -1,-2
    ext = rows+((x,y),)
    bad[x],bad[y] = {t[i][0]},{t[j][1]}
    ext,bad = network(ext,bad)
    cert = phases.discover(ext,bad)
    sub,keep,lift = phases.project(ext,bad,cert['maps'])
    assert keep==sorted([i,j,10])
    for z in solutions(sub,bad):
        assert borrow.valid(ext,bad,lift(z))
    assert phases.solve(ext,bad)[0]=='sat'
    print('11 rows with external restrictions reduced to 3, verified all',
          len(solutions(sub,bad)),'surviving boundary choices')
    # Later extra interactions with a deleted row must invalidate replay.
    h = next(h for h in range(10) if h not in keep)
    bad[x].add(t[h][0])
    bad[t[h][0]].add(x)
    rejects(phases.project,ext,bad,cert['maps'])
    # Twisting one matching on a cycle must invalidate the coordinates.
    rows,bad,_ = shuffle(petersen(),4,401)
    for c in (0,1):
        a,b = t[i][c],t[j][c]
        bad[a].remove(b)
        bad[b].remove(a)
    for c in (0,1):
        a,b = t[i][c],t[j][1-c]
        bad[a].add(b)
        bad[b].add(a)
    assert not list(phases.regions(rows,bad))
    rejects(phases.project,rows,bad,cert['maps'])


def block():
    for builder,size in [(frozen,t) for t in (2,8,32)]+[(sparse_frozen,t) for t in (2,4,6)]:
        n,e = builder(size)
        rows = tuple(tuple(4*i+c for c in range(4)) for i in range(n))
        bad = defaultdict(set)
        for i,j in e:
            for c in range(4):
                bad[rows[i][c]].add(rows[j][c])
        rows,bad = network(rows,bad)
        old = tuple(r[i%4] for i,r in enumerate(rows))
        assert borrow.valid(rows,bad,old)
        chosen = set(old)
        assert all([len((bad[r[c]]&chosen)-{old[i]}) for c in range(4)]
                   ==[size*int(i%4!=c) for c in range(4)] for i,r in enumerate(rows))
        if builder==sparse_frozen:
            assert phases.stalled(rows,bad)
        maps = phases.discover(rows,bad)['maps']
        sub,keep,lift = phases.project(rows,bad,maps)
        new = lift(tuple(old[i] for i in keep))
        changes = sum(x!=y for x,y in zip(old,new))
        assert len(keep)==2 and changes==3*n//4 and all(new[i]==old[i] for i in keep)
        assert len(solutions(sub,bad))==12
        if builder==frozen:
            # Swap two unused labels on one complete bipartite component.
            a,b = sorted(set(range(4))-{i%4 for i in keep})
            witness = tuple(r[b] if i<n//2 and i%4==a else
                            r[a] if i>=n//2 and i%4==b else old[i] for i,r in enumerate(rows))
            assert borrow.valid(rows,bad,witness)
            assert sum(x!=y for x,y in zip(witness,old))==2*size
        print(builder.__name__,n,'rows, every nonidentity change needs at least',2*size,
              'rows, changed',changes,'with the same anchors')


def controls():
    rows,bad,_ = shuffle(petersen(),4,848)
    assert borrow.solve(rows,bad)[0]=='unknown'
    assert phases.solve(rows,bad)[0]=='sat'
    rejects(phases.replay,rows,bad,{'phase':{'square':0}})
    for n in (15,23,31):
        graph = odd_bridge(n)
        rows,bad,_ = shuffle(graph,4,71)
        assert phases.stalled(rows,bad) and borrow.find_step(rows,bad) is None
        status,x,cert = phases.solve(rows,bad)
        assert status=='sat' and cert['phase']['maps'] and borrow.valid(rows,bad,x)
        print('girth five, minimum degree four, rows',2*n,'reduced to two')
    rows,bad,_ = shuffle(polarity(11),4,31)
    assert phases.stalled(rows,bad) and phases.solve(rows,bad)[0]=='unknown'
    print('66-row control remains unknown')


def strip(key,graph,k,seed,active,records,write):
    args,truth = scramble(board(graph,k),seed)
    def check(eqs):
        assert not tight.deductions(eqs)[0]
        return phases.construct(eqs) if active else phases.deductions(eqs)
    answer,joined,certs = balance.strip(*args,deduce=check)
    assert len(certs)==1
    if write:
        records[key] = json.loads(json.dumps(certs[0]))
    guard,record = records[key]
    replay = tuple(joined.values())
    assert borrow.replay_guard(replay,guard,record)[0]==('sat' if active else 'unsat')
    wrong = deepcopy(record)
    if active:
        pattern = wrong['phase']['maps'][0][1]
        pattern[:] = [0]*len(pattern)
    else:
        wrong['phase']['square'] = -1
    rejects(borrow.replay_guard,replay,guard,wrong)
    holes,rows,cols = args
    assert answer.keys()==holes and (answer!=truth)==active
    left,right = defaultdict(set),defaultdict(set)
    for (i,j),v in answer.items():
        assert v not in left[i] and v not in right[j]
        left[i].add(v)
        right[j].add(v)
    assert left==rows and right==cols
    print(key,'verified digits',len(answer),'changed',sum(v!=truth[p] for p,v in answer.items()))


def grids(deduce=phases.deductions,flag="phases"):
    rng = Random(42198)
    live,units,al,cells,board_fn = initial([0]*16)
    truth = [board_fn(s) for s in covers(live,units,al)]
    for i in range(400):
        grid = [v if rng.random()<.36 else 0 for v in rng.choice(truth)]
        if i%2:
            grid[rng.randrange(16)] = rng.randint(1,4)
        answers = {z for z in truth if all(not x or x==y for x,y in zip(grid,z))}
        live,units,al,cells,board_fn = initial(grid)
        live,al,_ = balance.reduce_events(live,units,al,deduce=deduce)
        assert {board_fn(s) for s in covers(live,units,al)}==answers
        result = solve(grid,**{flag:True})
        if result['status']=='sat':
            assert result['grid'] in answers
        if result['status']=='unsat':
            assert not answers
    print('400 small grids preserved every solution')
    lines = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    before = after = removed = 0
    for s in list(EXAMPLES)+[line.split()[-2] for line in lines]:
        grid = list(map(int,s))
        live,units,al,cells,board_fn = initial(grid)
        live,al = close(live,units,al)
        before += live.bit_count()==81
        reduced,_,_ = balance.reduce_events(live,units,al,deduce=deduce)
        assert reduced
        removed += live.bit_count()-reduced.bit_count()
        if reduced.bit_count()==81:
            valid(board_fn(reduced),grid)
            after += 1
    print('57 archived grids, pair-only',before,'after',after,'removed',removed)


def run(write,large):
    path = Path(__file__).with_name('phase_proofs.json')
    records = {} if write else json.loads(path.read_text())
    small()
    boundary()
    block()
    controls()
    for k in (3,4):
        strip('petersen'+str(k),petersen(),k,871,True,records,write)
    strip('odd',odd_bridge(15),4,712,True,records,write)
    strip('frozen',frozen(3),4,871,True,records,write)
    strip('q17',polarity(17),3,871,False,records,write)
    grids()
    if large:
        graph = polarity(37)
        rows,bad,_ = shuffle(graph,4,871)
        assert phases.stalled(rows,bad)
        print('large graph',len(rows),'rows',len(graph[1]),'edges, older stall criteria verified')
        strip('q37',graph,4,437,False,records,write)
    if write:
        assert large
        path.write_text(json.dumps(records,separators=(',',':'))+'\n')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    run('--write' in sys.argv,'--large' in sys.argv)
