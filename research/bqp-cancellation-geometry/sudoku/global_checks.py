"""Replay the automatic aggregation tests. Use --write to replace the saved records."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

from . import balance, capacity, composition, global_counts as gc, global_family as family
from . import tight, tight_family
from .moment_checks import relabel
from . import global_weights as gw
from .phase_checks import rejects
from .sudoku import search, start
from .sudoku_checks import EXAMPLES,valid

ROOT = Path(__file__).parent


def signed(data,seed):
    groups,truth = data
    rows,names = relabel(groups,Random(seed),len(truth))
    expected = {abs(x):int(value==(x>0)) for x,value in zip(names,truth)}
    return rows,expected


def proof_depth(steps):
    depths = []
    for step in steps:
        depths.append(0 if 'clique' in step else 1+max(depths[j] for j in step['using']))
    return max(depths,default=0)


def controlled():
    for depth in (1,2,3):
        data = family.system(3,[2]*4,depth=depth)
        for seed in range(3):
            rows,truth = signed(data,4013+seed)
            fixed,_,proof = gc.deductions(rows)
            assert fixed==truth and proof_depth(proof)==depth+1
        print('Nested, rounds',depth+1,'fixed',len(truth),'three signed shuffles')
    for t in (1,2,4,12):
        data = family.system(2*t+1,[2]*(3*t+1))
        rows,truth = signed(data,671)
        if t<5:
            assert not tight.deductions(rows)[0]
        fixed,_,steps = gc.deductions(rows)
        assert fixed==truth
        assert [s['cap'] for s in steps if 'cap' in s]==[t,t,t,0]
        print('Uniform, requests',3*t+1,'slots each',2*t+1,'rows',len(rows),
              'pool cap',t,'fixed',len(fixed))
    rows,_ = signed(tight_family.encode(tight_family.cyclic(4),split=False),443)
    assert not gc.deductions(rows)[0] and len(tight.deductions(rows)[0])==65
    print('Overlapping resource control, global pass 0, old modular pass 65')


def feasible(slots,costs):
    for labels in product(range(3),repeat=len(costs)):
        total = [0]*3
        for p,c in zip(labels,costs):
            total[p] += c
        if max(total)<=slots:
            return True
    return False


def variants():
    records = {}
    for slots,costs,expected in [
            (5,[4]+[2]*5,[False,True,True,True,True]),
            (11,[6]*4+[2],[False,False,True,True,True]),
            (10,[7]*3+[4,4],[False,False,False,True,True]),
            (6,[5,5,3,2,2],[False]*4+[True])]:
        assert not feasible(slots,costs)
        eq,truth = signed(family.system(slots,costs),275)
        assert not tight.deductions(eq)[0]
        rows = gc.prepare(eq)[2]
        hits = []
        for kw in (dict(weighted=False),dict(ranked=False,scaling=False,score_steps=0),
                   dict(scaling=False,score_steps=0),dict(score_steps=0),{}):
            cert = gc.discover(rows,cover=False,reserves=False,**kw)
            bounds = gc.replay(rows,cert)
            hits.append(any(b.cap==0 for b in bounds))
        assert hits==expected
        assert gc.deductions(eq)[0]==(truth if hits[-1] else {})
        if slots==11:
            assert len(cert[-1]['demands'])==4 and cert[-1]['mode']=='rank'
        if slots==10:
            assert cert[-1]['mode']==[2,7]
        if slots==6:
            assert isinstance(cert[-1]['mode'],dict)
            # These are all breakpoints of the demand below one, even beyond the cap.
            for c in costs:
                for j in range(1,c):
                    assert sum(j*w//c for w in costs)<=3*(j*slots//c)
        if hits[-1]:
            records[str(slots)] = dict(costs=costs,steps=cert)
        print('Slots',slots,'costs',costs,'count/weight/rank/scale/score',list(map(int,hits)),
              'final mode',cert[-1]['mode'])
    return records


def packing_checks():
    rng = Random(711)
    possible = found = 0
    for i in range(80):
        slots = rng.randint(3,9)
        costs = [rng.randint(2,slots) for _ in range(rng.randint(3,6))]
        eq,truth = signed(family.system(slots,costs),500+i)
        yes = feasible(slots,costs)
        fixed,_,_ = gc.deductions(eq)
        assert not fixed or (not yes and fixed==truth)
        possible += yes
        found += bool(fixed)
    print('80 small packing cases, feasible',possible,'refuted',found,'false exclusions 0')


def multipliers():
    rng = Random(37)
    found = 0
    for _ in range(500):
        m = rng.randint(2,8)
        weights = [rng.randint(1,m+1) for _ in range(m)]
        sizes = [rng.randint(1,10) for _ in range(rng.randint(2,5))]
        parents = [gc.Law(dict(enumerate(weights)),sizes[0],m)]
        parents += [gc.Law({},s,0) for s in sizes[1:]]
        result = gc.multiplier([(i,(i,)) for i in range(m)],parents)
        # Check both ends of every constant interval of the rounded sums.
        breaks = sorted({Fraction(j,w) for w in weights+sizes for j in range(w+1)})
        tests = breaks[:-1]+[(x+y)/2 for x,y in zip(breaks,breaks[1:])]
        def violates(f):
            return sum(int(f*w) for w in weights)>sum(int(f*s) for s in sizes)
        assert bool(result)==any(map(violates,tests))
        if result:
            assert violates(Fraction(*result))
            found += 1
    print('500 breakpoint comparisons, hits',found)


def scores():
    rng = Random(714)
    for k in range(500):
        n = rng.randint(1,9)
        score = [rng.randrange(9) for _ in range(n)]
        items = [(i,rng.randint(1,25)) for i in range(n)]
        space = rng.randrange(70)
        value,mask = gw.best((space,items),score)
        def cost(m):
            return sum(c for i,c in items if m>>i&1)
        def gain(m):
            return sum(s for i,s in enumerate(score) if m>>i&1)
        assert cost(mask)<=space and gain(mask)==value
        assert value==max(gain(m) for m in range(1<<n) if cost(m)<=space)
    print('500 score optimizations checked against every subset')

def coverage(double,write):
    equations,truth = signed(family.obstruction(double),557)
    fixed,joined,steps = gc.deductions(equations)
    assert len(steps[-1]['using'])==9
    if double:
        assert gc.discover(tuple(joined.values()),reserves=False)[-1]['cap']==1
        assert fixed==truth and 'cores' in steps[-1]['mode']
        print('Two large items fill a pool, old pass stalled, new reserve rule fixed',len(fixed))
        return
    rows = tuple(joined.values())
    assert fixed==truth
    assert gc.discover(rows,cover=False,reserves=False)[-1]['cap']==1
    path = ROOT/'global_cover.json'
    if write:
        path.write_text(json.dumps(steps[-1],separators=(',',':'))+'\n')
    assert steps[-1]==json.loads(path.read_text())
    assert len(steps[-1]['mode']['boxes'])==27
    bad = deepcopy(steps)
    bad[-1]['mode']['boxes'].pop()
    rejects(gc.replay,rows,bad)
    print('One large item fills a pool, prices alone stalled, 27 products verified, fixed',
          len(fixed),'damaged cover rejected')


def box_checks():
    rng = Random(5672)
    wins = 0
    for _ in range(300):
        domains = [set(range(rng.randint(2,4))) for _ in range(rng.randint(1,5))]
        boxes = [[set(rng.sample(sorted(d),rng.randint(1,len(d)))) for d in domains]
                 for i in range(rng.randint(1,5))]
        if gc.global_cover.covers(domains,boxes):
            wins += 1
            for point in product(*domains):
                assert any(all(x in s for x,s in zip(point,box)) for box in boxes)
    assert wins>0
    print('300 random box unions, all',wins,'positive lower bounds checked exhaustively')


def strips():
    for label,make in [
        ('prior 12-hole',lambda:capacity.puzzle(12,chain=True)[0]),
        ('two nested levels',lambda:family.puzzle(3,[2]*4,depth=2)),
        ('uniform',lambda:family.puzzle(7,[2]*10)),
        ('scaled',lambda:family.puzzle(10,[7]*3+[4,4])),
        ('scored',lambda:family.puzzle(6,[5,5,3,2,2]))]:
        board = make()
        args,truth = capacity.scramble(board,25481)
        del board
        def compare(equations):
            old = tight.deductions(equations)[0]
            if label!='prior 12-hole':
                assert not old
            else:
                assert old
            return gc.deductions(equations)
        result,rows,steps = balance.strip(*args,deduce=compare)
        assert result==truth
        if label=='scaled':
            assert steps[-1]['mode']==[2,7]
        if label=='scored':
            assert isinstance(steps[-1]['mode'],dict)
        print('Scrambled Sudoku strip',label,'rows',len(rows),'rounds',proof_depth(steps),
              'verified digits',len(result),flush=True)
        del args,truth,result,steps,rows


def grid_checks():
    boards = search(*start([0]*16),limit=289)
    assert len(boards)==288
    rng = Random(2714)
    for i in range(120):
        puzzle = [x if rng.random()<.3 else 0 for x in rng.choice(boards)]
        if i%2:
            puzzle[rng.randrange(16)] = rng.randint(1,4)
        live,_ = composition.run(puzzle,limits=(),global_counts=True)
        for ans in boards:
            if all(not x or x==v for x,v in zip(puzzle,ans)):
                assert not start(ans)[1]&~live
    print('120 partial 4x4 grids, every completion preserved')
    lines = (ROOT/'fresh.log').read_text().splitlines()[1:]
    puzzles = list(EXAMPLES)+[s.split()[-2] for s in lines]
    removed = 0
    for s in puzzles:
        grid = list(map(int,s))
        result = composition.solve(grid,global_counts=True)
        assert result['status']=='unique'
        valid(result['grid'],grid)
        removed += result['stats'].get('global_counts',{}).get('removed',0)
    print(len(puzzles),'ordinary archived grids completed, extra global removals',removed)


def replay(saved):
    for key,item in saved.items():
        eq,_ = signed(family.system(int(key),item['costs']),275)
        rows = gc.prepare(eq)[2]
        steps = item['steps']
        assert gc.replay(rows,steps)[-1].cap==0
        bad = deepcopy(steps)
        bad[-1]['using'].pop()
        rejects(gc.replay,rows,bad)
        bad = deepcopy(steps)
        bad[0]['clique'][0] = bad[0]['clique'][1]
        rejects(gc.replay,rows,bad)
        bad = deepcopy(steps)
        bad[-1]['demands'].append(bad[-1]['demands'][0])
        rejects(gc.replay,rows,bad)
        if key=='10':
            bad = deepcopy(steps)
            bad[-1]['mode'] = [1,2]
            rejects(gc.replay,rows,bad)
        if key=='6':
            bad = deepcopy(steps)
            bad[-1]['mode']['scores'] = [1]*5
            rejects(gc.replay,rows,bad)
    print('Four saved proofs replayed, fourteen damaged proofs rejected')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    path = ROOT/'global_proofs.json'
    records = variants()
    if '--write' in sys.argv:
        path.write_text(json.dumps(records,separators=(',',':'))+'\n')
    data = json.loads(path.read_text())
    assert records==data
    replay(data)
    multipliers()
    scores()
    box_checks()
    coverage(False,'--write' in sys.argv)
    coverage(True,False)
    packing_checks()
    controlled()
    strips()
    grid_checks()
