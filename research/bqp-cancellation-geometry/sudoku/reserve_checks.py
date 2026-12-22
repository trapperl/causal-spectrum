"""Run from the parent directory with assertions enabled. --write saves the records."""
from copy import deepcopy
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys

from . import balance,capacity,global_counts as gc,global_family,unique_family
from . import reserve as r,reserve_family as f
from .global_checks import signed
from .phase_checks import rejects


def previous():
    equations,truth = signed(global_family.obstruction(True),557)
    fixed,joined,steps = gc.deductions(equations)
    rows = tuple(joined.values())
    step = steps[-1]
    assert fixed==truth and len(fixed)==240805 and step['cap']==0
    options = [set(rows[i])-{-a} for i,a in step['demands']]
    laws = gc.replay(rows,steps)
    parents = [laws[i] for i in step['using']]
    proof = step['mode']
    info = r.verify(options,parents,proof)
    assert info['patterns']==info['peak']==27 and info['axes']==3
    assert [len(g) for g in proof['cores']]==[4]*3
    for change in range(4):
        bad = deepcopy(proof)
        if change==0:
            bad['cores'].pop()
        elif change==1:
            bad['cores'][0].pop()
        elif change==2:
            bad['reserve'] = 99
        else:
            bad['cores'].append(bad['cores'][0])
        rejects(r.verify,options,parents,bad)
    rejects(r.verify,options,[parents[0]._replace(space=40),*parents[1:]],proof)
    print('Original two-request case, fixed',len(fixed),'axes',info['axes'],
          'forbidden triples',info['patterns'],'five corruptions rejected')
    return dict(seed=557,final_step=step)


def strip(data,seed,active):
    board = unique_family.Board(unique_family.compile_graph(*capacity.ternary(*data)))
    args,truth = capacity.scramble(board,seed)
    del board
    def fill(rows):
        witness = r.construct(rows)
        assert witness is not None
        return witness,{},[]
    answer,_,steps = balance.strip(*args,deduce=fill if active else gc.deductions)
    holes,rows,cols = args
    assert answer.keys()==holes
    for (i,j),x in answer.items():
        rows[i].remove(x)
        cols[j].remove(x)
    assert not any(rows.values()) and not any(cols.values())
    changed = sum(answer[key]!=x for key,x in truth.items())
    assert bool(changed)==active
    if not active:
        assert 'cores' in steps[-1]['mode'] and steps[-1]['cap']==0
    print('Scrambled Sudoku strip, verified',len(answer),'digits, differences from generator',changed)


def boards():
    strip(global_family.obstruction(True,compact=True),8942,False)
    data = f.system(3,2,[((0,v),(1,v),(2,v)) for v in range(3)])
    equations,truth = signed(data,620)
    answer = r.construct(equations)
    assert answer and answer!=truth
    assert all(sum(answer[abs(x)]==(x>0) for x in g)==1 for g in equations)
    strip(data,173,True)


def chains():
    for conflict in (True,False):
        options,parents = f.interface(100,100,f.chain(100,conflict),723)
        proof,result = next(r.proposals(options,parents))
        assert result['peak']==27 and result['axes']==100
        assert result['status']==('impossible' if conflict else 'possible')
        if conflict:
            assert r.verify(options,parents,proof)==result
        else:
            answer = r.allocate(options,parents,proof,result['assignment'])
            assert answer and all(x in g for x,g in zip(answer,options,strict=True))
        print('Chain, 100 blocks, threshold 100, requests',len(options),result['status'],
              'peak',result['peak'],'total table volume',result['entries'])


def dense():
    options,parents = f.interface(15,2,f.dense(15),13)
    proof,info = next(r.proposals(options,parents))
    assert r.verify(options,parents,proof)==info
    cert = info['arithmetic']
    assert cert['modulus']==3 and cert['rows']==455 and len(cert['combination'])==4
    print('Dense, 15 blocks, learned',cert['rows'],'equations modulo 3, contradiction uses',
          len(cert['combination']))
    bad = [tuple((i,x) for i in s) for s in combinations(range(9),3) for x in range(3)]
    options,parents = f.interface(9,2,bad,13)
    failed,info = next(r.proposals(options,parents))
    assert info['counts']['capacities']==[2]*3 and r.verify(options,parents,failed)==info
    print('No monochromatic triple, 9 blocks, inferred capacities',info['counts']['capacities'])
    return dict(seed=13,blocks=15,k=2,proof=proof,arithmetic=cert)


def exceptions():
    """Equal marginal capacities, different joint feasibility."""
    for t in (3,5):
        n = 3*t
        for shared in (True,False):
            special = [tuple(range(t)) if shared else tuple(range(x*t,(x+1)*t))
                       for x in range(3)]
            bad = [tuple((i,x) for i in s) for s in combinations(range(n),t)
                   for x in range(3) if s!=special[x]]
            options,parents = f.interface(n,2,bad,13)
            proof,info = next(r.proposals(options,parents))
            domains,bans = r.project(r.layout(options,parents),parents,proof)
            assert r.eliminate(domains,bans)['status']=='unknown'
            assert not r.count_components(domains,bans) and not r.modular(domains,bans)
            assert info['attainment'][0]['sizes']==[1]*3
            if shared:
                assert info['status']=='impossible' and r.verify(options,parents,proof)==info
            else:
                assert info['status']=='possible'
                assert r.allocate(options,parents,proof,info['assignment'])
                rejects(r.verify,options,parents,proof)
            if t==3:
                assert any(allowed(a,bad) for a in product(range(3),repeat=n))!=shared
            if not shared:
                assert allowed([i//t for i in range(n)],bad)
        print('Exception sets of size',t,'shared refuted, disjoint lifted, prior tests undecided')


def allowed(values,bad):
    return all(any(values[i]!=v for i,v in pattern) for pattern in bad)


def controls():
    rows = [[(j,2,3*i+j) for j in choices]
            for i,choices in enumerate([(0,1,2)]*4+[(2,3,4,5)])]
    assert list(r.cores(rows,set(range(5)),[3]*6))==[[0,1,2,3]]
    print('Matching found the four-request shortage within a connected five-request group')
    rng = Random(957)
    hits = 0
    for t in range(200):
        n = 3+t%4
        base = [tuple((i,x) for i in range(j,j+3)) for j in range(n-2) for x in range(3)]
        universe = [tuple(zip(s,v)) for s in combinations(range(n),3)
                    for v in product(range(3),repeat=3)]
        bad = sorted(set(base+rng.sample(universe,rng.randrange(len(universe)+1))))
        if t==0:
            bad = universe[:-1]
        feasible = any(allowed(values,bad) for values in product(range(3),repeat=n))
        options,parents = f.interface(n,2+t%5,bad,t)
        proof,result = next(r.proposals(options,parents))
        assert result['status']==('possible' if feasible else 'impossible')
        domains,bans = r.project(r.layout(options,parents),parents,proof)
        if r.count_components(domains,bans):
            assert not feasible
        if feasible:
            answer = r.allocate(options,parents,proof,result['assignment'])
            assert answer and all(x in g for x,g in zip(answer,options,strict=True))
            rejects(r.verify,options,parents,proof)
            hits += 1
        else:
            assert r.verify(options,parents,proof)==result
    print('200 shuffled systems checked exhaustively,',hits,'active assignments lifted')


def mixed():
    """Brute-force arbitrary prices, repeated destinations and heterogeneous capacities."""
    rng = Random(131)
    refuted = possible = 0
    for _ in range(1000):
        size = rng.randint(2,5)
        options = []
        parents = [gc.Law({},rng.randrange(1,12),0) for _ in range(size)]
        x = 0
        for i in range(rng.randint(2,7)):
            options.append([])
            for k in range(rng.randint(1,3)):
                x += 1
                rng.choice(parents).weights[x] = rng.randint(1,9)
                options[-1].append(x)
        feasible = any(all(sum(p.weights.get(x,0) for x in chosen)<=p.space for p in parents)
                       for chosen in product(*options))
        possible += feasible
        proof = r.discover(options,parents)
        if proof:
            r.verify(options,parents,proof)
            assert not feasible
            refuted += 1
    print('1000 mixed-weight controls, feasible',possible,'refuted',refuted,'false exclusions 0')


if __name__=='__main__':
    controls()
    chains()
    record = dict(dense=dense(),original=previous())
    exceptions()
    path = Path(__file__).with_name('reserve_proof.json')
    content = json.dumps(record,indent=2)+'\n'
    if '--write' in sys.argv:
        path.write_text(content)
    assert content==path.read_text()
    boards()
    mixed()
