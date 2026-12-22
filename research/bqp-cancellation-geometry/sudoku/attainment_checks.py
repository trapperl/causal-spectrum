"""Tests for recovering assignments that attain a counting bound."""
from itertools import combinations,product
from random import Random
from math import comb
from pathlib import Path
import json
import sys
from . import attainment_family as family
from . import attainment as at,guarded_choices as guard,global_counts as gc
from . import unique_family,capacity,balance,reserve
from .global_checks import signed
from .phase_checks import rejects


def exceptions(t,shared):
    special = [tuple(range(t)) if shared else tuple(range(x*t,(x+1)*t)) for x in range(3)]
    return [tuple((i,x) for i in s) for s in combinations(range(3*t),t)
            for x in range(3) if s!=special[x]]


def system(n,bad):
    values = [True]+[False]*(3*n)
    rows = [(0,3*i+1,3*i+2,3*i+3) for i in range(n)]
    for pattern in bad:
        options = [0]
        for i,x in pattern:
            z = len(values)
            values.extend([False,True])
            rows.append((1+3*i+x,z,z+1))
            options.append(z)
        rows.append(tuple(options))
    return rows,values


def strips():
    record = {}
    for shared in (True,False):
        data = system(9,exceptions(3,shared))
        eq,expected = signed(data,310)
        rows = gc.prepare(eq)[2]
        assert gc.discover(rows,reserves=False)[-1]['cap']>0
        fixed,_,steps = gc.deductions(eq)
        if shared:
            assert fixed==expected and len(fixed)==1522
            step = steps[-1]
            info = guard.verify(rows,step)
            assert info['attainment'][0]['sizes']==[1]*3
            assert len(step['axes'])==9 and len(step['tests'])==249
            assert gc.replay(rows,[step])[0].cap==0
            rejects(gc.replay,rows,[dict(step,guard=-step['guard'])])
            rejects(gc.replay,rows,[dict(step,axes=step['axes'][1:])])
            rejects(gc.replay,rows,[dict(step,tests=[*step['tests'],step['axes'][0]])])
            record = dict(seed=310,step=step,trace=info['attainment'])
        else:
            assert not fixed
            answer = guard.construct(eq)
            assert answer and answer!=expected
            rejects(guard.verify,rows,next(guard.suggest(rows,gc.offers(rows))))
        board = unique_family.Board(unique_family.compile_graph(*capacity.ternary(*data)))
        args,truth = capacity.scramble(board,415)
        del board
        def fill(eqs):
            ans = guard.construct(eqs)
            assert ans
            return ans,{},[]
        answer,_,steps = balance.strip(*args,deduce=gc.deductions if shared else fill)
        if shared:
            assert 'guard' in steps[-1]
        holes,rs,cs = args
        assert answer.keys()==holes
        for (i,j),x in answer.items():
            rs[i].remove(x)
            cs[j].remove(x)
        assert not any(rs.values()) and not any(cs.values())
        changed = sum(answer[k]!=x for k,x in truth.items())
        assert (changed==0)==shared
        print('Shared' if shared else 'Disjoint','exception, verified',len(answer),
              'Sudoku digits, differences from generator',changed)
    return record


def state_checks():
    rng = Random(60)
    for k in range(1200):
        v = rng.randint(3,11)
        t = rng.randint(1,v)
        values = tuple((x,x) for x in range(v))
        all_sets = list(combinations(values,t))
        bad = set(rng.sample(all_sets,rng.randrange(len(all_sets)+1)))
        c = max(j for j in range(v+1) if comb(j,t)<=len(all_sets)-len(bad))
        core = {i for i in range(v) if rng.random()<.9}
        actual = at.states(at.Group(values,bad,c),core,t)
        expected = [s for s in combinations(values,c) if all(i in core for i,x in s)
                    and not any(p in bad for p in combinations(s,t))]
        assert sorted(actual)==expected
    print('1200 group tables agreed with exhaustive enumeration')
    # Large cap and tiny arity. Scanning all candidate fillings would be prohibitive.
    values = tuple((i,i) for i in range(100))
    bad = {pair for pair in combinations(values,2) if pair[1][0]>=50}
    assert at.states(at.Group(values,bad,50),set(range(100)),2)==[values[:50]]
    print('100 values, cap 50, recovered the sole filling among',comb(100,50),'subsets')


def controls():
    rng = Random(994)
    for trial in range(600):
        n = rng.randint(2,6)
        domains = [tuple(range(rng.randint(1,3))) for _ in range(n)]
        bad = set()
        for k in range(rng.randint(1,35)):
            ids = sorted(rng.sample(range(n),rng.randint(1,n)))
            bad.add(tuple((i,rng.choice(domains[i])) for i in ids))
        answers = [a for a in product(*domains)
                   if all(any(a[i]!=x for i,x in p) for p in bad)]
        status,values,traces = at.solve(domains,bad)
        if status=='impossible':
            assert not answers
        elif status=='possible':
            assert tuple(values) in answers
        for trace in traces:
            for i,x in trace.get('forced',()):
                assert all(a[i]==x for a in answers)
    print('600 mixed-arity systems, all conclusions and forced choices checked')


def encode(tables):
    """Compile a list of allowed fillings to unnamed bans on its local support."""
    t = len(tables[0][0])
    domains = [[] for _ in range(t*len(tables))]
    bad = set()
    for g,table in enumerate(tables):
        support = sorted(set().union(*table))
        for i in support:
            domains[i].append(g)
        for s in combinations(support,t):
            if s not in table:
                bad.add(tuple((i,g) for i in s))
    return domains,bad


def binary():
    rng = Random(907)
    hits = 0
    for trial in range(200):
        n = rng.randrange(3,9)
        deck = list(range(3*n))
        rng.shuffle(deck)
        tables = []
        for i in range(n):
            first = tuple(sorted(deck[3*i:3*i+3])) if trial%2 else tuple(sorted(rng.sample(deck,3)))
            other = tuple(sorted(rng.sample(deck,3)))
            while first==other:
                other = tuple(sorted(rng.sample(deck,3)))
            tables.append([first,other])
        rows = [[tuple((i,g) for i in s) for s in table] for g,table in enumerate(tables)]
        valid = any(len(set().union(*option))==3*n for option in product(*tables))
        trace = {}
        status,answer = at.compatible(rows,set(deck),trace)
        assert status==('possible' if valid else 'impossible')
        hits += valid
    print('200 binary filling systems decided, feasible',hits)
    n = 100
    # Each group takes its own block of three positions or the following block.
    tables = [[tuple(range(3*i,3*i+3)),tuple(range(3*j,3*j+3))]
              for i in range(n) for j in [(i+1)%n]]
    domains,bad = encode(tables)
    status,answer,traces = at.solve(domains,bad)
    assert status=='possible' and traces[0]['sizes']==[2]*n
    assert all(any(answer[i]!=x for i,x in p) for p in bad)
    print('100 coupled groups with two fillings each, found one cover of 300 positions')


def cyclic():
    m = 6
    tables = [[(j,m+(i+j)%m,*range(2*m+i*(m-2),2*m+(i+1)*(m-2)))
               for j in range(m)] for i in range(m)]
    domains,bad = encode(tables)
    info = reserve.analyze(domains,bad)
    trace = info['attainment'][0]
    assert info['status']=='impossible' and trace['surviving']==36 and trace['modulus']==2
    print('Six groups,',len(bad),'bans, all 36 fillings survived pair checks, refuted modulo 2')
    return trace


def boundary():
    # A five-cycle, five copies adjacent to the original neighbors, and a hub.
    edges = [(i,(i+1)%5) for i in range(5)]
    edges += [(5+i,j) for i in range(5) for j in ((i-1)%5,(i+1)%5,10)]
    assert not any(all(row[i]!=row[j] for i,j in edges) for row in product(range(3),repeat=11))
    domains,bad = family.projected(family.color_tables(11,edges))
    assert len(domains)==155 and len(bad)==116401
    info = reserve.analyze(domains,bad)
    trace = info['attainment'][0]
    assert info['status']=='impossible' and trace['sizes']==[3]*31 and trace['surviving']==93
    proof = trace['substitutions']
    assert len(proof['projection'])==20 and len(proof['maps']['steps'])==1
    print('11-vertex graph, impossible by enumeration, 31 groups reduced to 11 then 5, refuted')
    for different in (False,True):
        extends = any(a!=b and a not in (0,int(different)) and b not in (0,int(different))
                      for a,b in product(range(3),repeat=2))
        assert extends!=different
    # Check a degree-reduced triangle and a degree-reduced complete graph.
    for k in (3,4):
        n,edges = family.degree_five(list(combinations(range(k),2)))
        tables = family.color_tables(n,edges)
        rows = [[tuple((i,g) for i in s) for s in table] for g,table in enumerate(tables)]
        status,answer = at.compatible(rows,set(range(5*len(rows))),{})
        assert status==('possible' if k==3 else 'impossible')
    print('Equality gadget, triangle and four-clique checked after degree reduction')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    state_checks()
    controls()
    binary()
    boundary()
    record = dict(cyclic=cyclic(),shared=strips())
    path = Path(__file__).with_name('attainment_proof.json')
    content = json.dumps(record,indent=2)+'\n'
    if '--write' in sys.argv:
        path.write_text(content)
    assert path.read_text()==content
