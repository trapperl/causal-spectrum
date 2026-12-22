"""End-to-end tests for uncovering and replaying substitutions between fillings."""
from collections import Counter,defaultdict
from copy import deepcopy
from functools import partial
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

from . import attainment,attainment_family as family,balance,borrow,borrow_family
from . import capacity,global_counts as gc,local_maps,reserve,substitutions as sub,tight_family
from .global_checks import signed
from .phase_checks import rejects


def shuffled(tables,seed):
    rng = Random(seed)
    renamed = rng.sample(range(5*len(tables)),5*len(tables))
    result = []
    for g,table in enumerate(tables):
        row = [tuple((renamed[i],g) for i in s) for s in table]
        rng.shuffle(row)
        result.append(row)
    rng.shuffle(result)
    return result


def boundary():
    domains,bans = family.projected(family.color_tables(*borrow_family.tower(5,1)))
    rng = Random(7142)
    axes = rng.sample(range(len(domains)),len(domains))
    names = rng.sample(range(1000,100000),len(domains)*3)
    domains = [tuple(names[i*3:i*3+3]) for i in range(len(domains))]
    bans = {tuple(sorted((axes[i],domains[axes[i]][x]) for i,x in p)) for p in bans}
    assert len(bans)==116401
    result = reserve.analyze(domains,bans)
    trace, = result['attainment']
    assert result['status']=='impossible' and trace['surviving']==93
    record = trace['substitutions']
    (t,groups,core,seats), = attainment.layers(domains,bans)
    tables = [attainment.states(g,core,t) for g in groups]
    rows,bad,_ = sub.network(tables)
    assert borrow.solve(rows,bad,parity=False)[0]=='unknown'
    assert len(record['projection'])==20 and len(record['maps']['steps'])==1
    assert sub.from_tables(tables,core,json.loads(json.dumps(record)))[0]=='impossible'
    wrong = next(i for i,adj in enumerate(borrow.adjacency(rows,bad)) if len(adj)>2)
    for mode in range(4):
        broken = deepcopy(record)
        step = broken['maps']['steps'][0]
        if mode==0:
            broken['projection'][0] = [wrong]
        elif mode==1:
            step['swaps'] = []
        elif mode==2:
            step['down'][0][2].pop()
        else:
            step['up'][0][1].pop()
        rejects(sub.from_tables,tables,core,broken)
    print('116401 shuffled bans, 93 fillings, 31 to 11 to 5 groups, impossible, four damaged records rejected')
    return dict(seed=7142,proof=record)


def wrapped(n):
    return family.color_tables(*family.degree_five(borrow_family.tower(n,1)[1]))


def layers():
    for n in (5,6,7,8):
        tables = wrapped(n)
        for seed in (101,902):
            data = shuffled(tables,seed)
            core = set(range(5*len(data)))
            status,answer,record = sub.from_tables(data,core)
            assert status==('impossible' if n%2 else 'possible')
            sizes = Counter(map(len,record['projection']))
            assert sizes[4]==6*n-1 and sizes[1]==46*n-7
            assert len(record['maps']['steps'])==1
            assert sub.from_tables(data,core,json.loads(json.dumps(record)))[:2]==(status,answer)
            if seed==101:
                broken = deepcopy(record)
                merge = next(op for op in broken['projection'] if len(op)==4)
                merge[0],merge[2] = merge[2],merge[0]
                rejects(sub.from_tables,data,core,broken)
            if answer:
                assert answer.keys()==core
                assert all(any(all(answer[i]==g for i,g in s) for s in table) for table in data)
        print('Cycle',n,'groups',len(tables),'restorable',sizes[1],'merged',sizes[4],
              'remaining',2*n+1,'binary',n,status,'two shuffles')


def strips():
    for n,tables in [(5,family.color_tables(*borrow_family.tower(5,1))),(6,wrapped(6))]:
        eq,truth = signed(tight_family.encode(tables),871)
        assert not borrow.signed(eq,parity=False)[0]
        fixed,joined,steps = gc.deductions(eq)
        if n==5:
            assert fixed==truth and 'substitution' in steps[-1]
            rows = tuple(joined.values())
            step = steps[-1]
            assert gc.replay(rows,[step])[0].cap==0
            rejects(gc.replay,rows,[dict(step,active=-step['active'])])
            rejects(gc.replay,rows,[dict(step,substitution=None)])
        else:
            assert not fixed
            chosen,joined,records = sub.signed(eq,witness=True)
            assert chosen!=truth and len(chosen)==len(truth)
            assert all(sum(chosen[abs(x)]==(x>0) for x in row)==1 for row in eq)
            assert borrow.replay_guard(joined.values(),*records[0])[0]=='sat'
        board = tight_family.puzzle(tables)
        args,key = capacity.scramble(board,913)
        del board
        engine = gc.deductions if n==5 else partial(sub.signed,witness=True)
        answer,_,proofs = balance.strip(*args,deduce=engine)
        assert proofs and (n!=5 or 'substitution' in proofs[-1])
        holes,rows,cols = args
        assert answer.keys()==holes
        for (i,j),x in answer.items():
            rows[i].remove(x)
            cols[j].remove(x)
        assert not any(rows.values()) and not any(cols.values())
        changed = sum(answer[pos]!=x for pos,x in key.items())
        assert bool(changed)==(n==6)
        print('Sudoku,',len(tables),'groups,',len(answer),'digits verified, changed',changed)


def controls():
    rng = Random(3009)
    outcomes = Counter()
    for trial in range(500):
        rows = [tuple(range(5*i+1,5*i+1+rng.randint(1,4))) for i in range(rng.randint(2,6))]
        excluded = defaultdict(set)
        threshold = rng.random()*.8
        for left,right in combinations(rows,2):
            for x,y in product(left,right):
                if rng.random()<threshold:
                    excluded[x].add(y)
        rows,bad = local_maps.network(rows,excluded)
        answers = {a for a in product(*rows) if borrow.valid(rows,bad,a)}
        status,answer,proof = sub.run(rows,bad)
        outcomes[status] += 1
        assert status!='unsat' or not answers
        assert status!='sat' or answer in answers
        assert sub.run(rows,bad,json.loads(json.dumps(proof)))[:2]==(status,answer)
        # Verify that projection preserves *every* choice of retained rows.
        for op in proof.get('projection',()):
            small,projected,_ = sub.apply(rows,bad,borrow.adjacency(rows,bad),op)
            answers = {a[:op[0]]+a[op[0]+1:] for a in answers}
            assert answers=={a for a in product(*small) if borrow.valid(small,projected,a)}
            rows,bad = small,projected
    print('500 enumerated networks, every projection checked, results',dict(outcomes))


def nested(n,levels):
    v,edges = borrow_family.tower(n,levels)
    k = levels+2
    # One option claims that color's position on every incident edge.
    groups = [[tuple(k*j+c for j,e in enumerate(edges) if i in e) for c in range(k)] for i in range(v)]
    groups += [[(k*j+c,) for c in range(k)] for j in range(len(edges)) for _ in range(k-2)]
    rng = Random(9341)
    rng.shuffle(groups)
    for g in groups:
        rng.shuffle(g)
    tables = [[tuple((i,g) for i in state) for state in table] for g,table in enumerate(groups)]
    status,ans,record = sub.from_tables(tables,set(range(k*len(edges))))
    assert status==('impossible' if n%2 else 'possible')
    assert len(record['projection'])==len(edges)*(k-2)
    assert len(record['maps']['steps'])==levels
    print('Nested',len(tables),'groups,',len(record['projection']),'restorable,',levels,'maps,',status)


def limit():
    for n in (9,10,12):
        names = {p:k for k,p in enumerate(combinations(range(n),2))}
        edges = [(names[i,j],names[j,k]) for i,j,k in combinations(range(n),3)]
        rows = [tuple(range(3*i,3*i+3)) for i in range(len(names))]
        excluded = defaultdict(set)
        for i,j in edges:
            for x,y in zip(rows[i],rows[j]):
                excluded[x].add(y)
        rows,bad = local_maps.network(rows,excluded)
        status,_,record = sub.run(rows,bad,palettes=False)
        assert status=='unknown' and len(record['projection'])==6 and not record['maps']['steps']
        status,_,record = sub.run(rows,bad)
        assert status=='unsat' and 'palettes' in record
        print('Shift graph,',len(rows),'groups, substitutions alone unknown, refuted by palettes')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    record = boundary()
    path = Path(__file__).with_name('substitution_proof.json')
    content = json.dumps(record,indent=2)+'\n'
    if '--write' in sys.argv:
        path.write_text(content)
    assert path.read_text()==content
    direct = shuffled(family.color_tables(*borrow_family.tower(5,1)),7)
    rows,bad,_ = sub.network(direct)
    status,_,proof = borrow.solve(rows,bad,parity=True)
    assert status=='unsat' and not proof['steps'] and 'cases' in proof['end']
    print('Independent comparison, older parity routine refutes the exposed 31 lists without a map')
    controls()
    limit()
    for n in (5,6):
        nested(n,2)
    layers()
    strips()
