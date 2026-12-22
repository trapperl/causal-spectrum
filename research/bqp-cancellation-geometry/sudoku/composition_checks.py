"""Replay from puzzle strings, without sending reference solutions to the solver."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

from . import composition as op
from .phase_checks import rejects
from .sudoku import read, search, start, structure
from .sudoku_checks import EXAMPLES, valid

ROOT = Path(__file__).parent


def small():
    rng = Random(8284)
    boards = search(*start([0]*16),limit=289)
    assert len(boards)==288
    for board in boards:
        for plan in op.plans(2):
            op.recover(board,2,plan)
    lifted = 0
    for i in range(120):
        puzzle = [x if rng.random()<.28 else 0 for x in rng.choice(boards)]
        if i%2:
            puzzle[rng.randrange(16)] = rng.randrange(1,5)
        solutions = [b for b in boards if all(not x or x==d for x,d in zip(puzzle,b))]
        live,stats = op.run(puzzle,limits=(4,))
        lifted += bool(stats['rounds'])
        for b in solutions:
            assert start(b)[1]&~live==0
        if read(4,live):
            assert solutions==[read(4,live)]
        if not live:
            assert not solutions
    assert lifted
    assert op.solve([1,1]+[0]*14)['status']=='unsat'
    assert op.solve([0]*81)['status']=='unknown'
    print('120 partial 4x4 comparisons against 288 grids, lifted',lifted)
    print('Inconsistent givens rejected, empty 9x9 unknown')
    # Positive control with a genuinely additive digit encoding.
    board = tuple(1+3*((i+s)%3)+(a+j)%3 for a,i,s,j in product(range(3),repeat=4))
    assert len(op.additive_classes(board))==9
    print('Additive control, all nine digits distinguished')


def collision(board,classes):
    """Find one explicit integer combination equating two distinct digit labels."""
    rows = []
    for point in product((1,2),repeat=4):
        row = Counter()
        for a,i,s,j in product(*[(0,x) for x in point]):
            row[board[27*a+9*i+3*s+j]] += (-1)**sum(map(bool,(a,i,s,j)))
        rows.append(row)
    def witness(d,e):
        eqs = [({j:row[v] for j,row in enumerate(rows)},(d==v)-(e==v))
               for v in range(1,10)]
        forms = op.arithmetic.parameterize(16,eqs)
        weights = [forms[i][1] for i in range(16)]
        return sum(map(abs,weights)),d,e,weights
    _,d,e,weights = min(witness(d,e) for group in classes for d,e in combinations(group,2))
    return [d,e,weights]


def check_collision(board,cert):
    """Independent integer check. Cell weights sum to zero on every axis line."""
    d,e,weights = cert
    assert len(weights)==16 and all(type(w)==int for w in weights)
    assert 1<=d<e<=9
    digit = Counter()
    lines = Counter()
    for pos,value in zip(product(range(3),repeat=4),board,strict=True):
        def compatible(j):
            return all(x==0 or x==1+(j>>(3-i)&1) for i,x in enumerate(pos))
        w = (-1)**pos.count(0)*sum(c for j,c in enumerate(weights) if compatible(j))
        digit[value] += w
        for i in range(4):
            lines[i,pos[:i]+pos[i+1:]] += w
    assert not any(lines.values())
    assert digit==Counter({d:1,e:-1})


def archive():
    fresh = (ROOT/'fresh.log').read_text().splitlines()[1:]
    puzzles = list(EXAMPLES)+[line.split()[-2] for line in fresh]
    assert len(set(puzzles))==57
    plans = op.plans(3)
    assert len(plans)==3 and all(t==8 for _,_,_,t in plans)
    print('Discovered (unit family, first axis, second axis, truth table)',plans)
    records = []
    base = 0
    for i,s in enumerate(puzzles,1):
        puzzle = tuple(map(int,s))
        result = op.solve(puzzle)
        assert result['status']=='unique'
        ans = result['grid']
        valid(ans,puzzle)
        for plan in plans:
            op.recover(ans,3,plan)
        classes = op.additive_classes(ans)
        assert len(classes)<9
        records.append(dict(puzzle=s,answer=''.join(map(str,ans)),classes=classes,collision=collision(ans,classes)))
        stats = result['stats']
        if stats['rounds']:
            print('Puzzle',i,stats)
        else:
            base += 1
    counts = Counter(len(r['classes']) for r in records)
    assert base==56 and counts=={1:26,2:3,3:26,5:1,6:1}
    print('57 verified, ordinary pair support',base,'additional completions',57-base)
    print('Distinct additive classes, number of puzzles',sorted(counts.items()))
    return records


def compare(puzzle,proof):
    live,allowed = op.partners.support(*start(puzzle))
    names = dict(op.projections(9,live))
    qs = [names[i,tuple(axes)] for i,axes in proof['questions']]
    links = proof['links']
    # Give each question its own two-outcome group without forming any joint.
    separate = op.lift(9,live,allowed,qs,[(i,i) for i in range(len(qs))])[0]
    print('Seven questions separately, remaining placements',separate.bit_count())
    assert len(qs)==7 and len(links)==6 and separate==live
    answer = op.replay(puzzle,proof)
    valid(answer,puzzle)
    damaged = deepcopy(proof)
    damaged['links'].pop()
    rejects(op.replay,puzzle,damaged)
    damaged = deepcopy(proof)
    damaged['questions'][0] = [0,[0]]
    rejects(op.replay,puzzle,damaged)
    cases = []
    for mask in range(1<<len(links)):
        items = [link for i,link in enumerate(links) if mask>>i&1]
        out,_,added = op.lift(9,live,allowed,qs,items)
        assert start(answer)[1]&~out==0
        assert (read(9,out)==answer)==(mask==63)
        cases.append([out.bit_count(),added,
                      [''.join(str(d+1) for d in range(9) if out>>(9*j+d)&1)
                       for j in range(81)]])
    print('Six joints, auxiliary events',cases[63][1],'all 64 subsets, complete only with all six')
    print('All but one, remaining placements',[cases[63^(1<<i)][0] for i in range(6)])
    print('Individual joints, remaining placements',[cases[1<<i][0] for i in range(6)])
    print('Rejected missing link and invalid question')
    return dict(puzzle=''.join(map(str,puzzle)),proof=proof,cases=cases)


def more(folder):
    lines = [s for s in (ROOT/'external.log').read_text().splitlines() if '.txt ' in s]
    assert len(lines)==20
    base = done = first = 0
    for line in lines:
        name,digest,*_ = line.split()
        s = (folder/name).read_text().strip()
        assert sha256(s.encode()).hexdigest()==digest
        grid = tuple(map(int,s))
        report = op.solve(grid)
        assert report['status']=='unique'
        valid(report['grid'],grid)
        stats = report['stats']
        steps = [r['remaining'] for r in stats['rounds']]
        print(name,stats['base'],steps,flush=True)
        base += not steps
        first += len(steps)<=1
        done += 1
    print('Champagne archive, baseline',base,'after at most one round',first,'final',done)
    rng = Random(761)
    original = tuple(map(int,EXAMPLES[2]))
    def axis():
        return [3*a+i for a in rng.sample(range(3),3) for i in rng.sample(range(3),3)]
    for _ in range(5):
        digits = [0]+rng.sample(range(1,10),9)
        swap = rng.randrange(2)
        rows,cols = axis(),axis()
        grid = tuple(digits[original[9*i+j if swap else 9*j+i]] for i in rows for j in cols)
        result = op.solve(grid)
        if result['status']=='unique':
            valid(result['grid'],grid)
        print('Relabeled third puzzle',result['status'],[r['remaining'] for r in result['stats']['rounds']],flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    if len(sys.argv)==3 and sys.argv[1]=='--more':
        more(Path(sys.argv[2]))
        sys.exit()
    small()
    records = archive()
    path = ROOT/'composition_proofs.json'
    puzzle = tuple(map(int,EXAMPLES[2]))
    write = '--write' in sys.argv
    if write:
        proof = op.compact(puzzle)
        path.write_text(json.dumps(dict(boards=records,third=proof),separators=(',',':'))+'\n')
    saved = json.loads(path.read_text())
    assert saved['boards']==records
    for entry in saved['boards']:
        check_collision(tuple(map(int,entry['answer'])),entry['collision'])
    print('57 integer collision certificates checked by direct line sums')
    data = compare(puzzle,saved['third'])
    page = ROOT/'Composition.html'
    prefix,tail = page.read_text().split('id="outcomes">',1)
    embedded,suffix = tail.split('</script>',1)
    if write:
        embedded = json.dumps(data,separators=(',',':'))
        page.write_text(prefix+'id="outcomes">'+embedded+'</script>'+suffix)
    assert json.loads(embedded)==data
    print('Saved proofs and every interactive grid replayed')
