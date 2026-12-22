"""Exercise discovery, its certificates, sharp modulus tests and a failure case."""
import json
from itertools import combinations,product
from pathlib import Path
from random import Random
import sys

from . import tight,divisor
from .arithmetic import Inconsistent,from_groups
from .balance import strip
from .capacity import bottlenecks,scramble
from .census import exchange
from .conditional import initial,close,solve
from .map_checks import covers
from .moment_checks import relabel
from .path_law_checks import compile_counts
from .squares import canonical
from .sudoku_checks import EXAMPLES,valid
from .tight_family import encode,cyclic,crowded,puzzle


def matchings():
    # Compare the maximum tight set or a returned deficit to every subset.
    checked = 0
    for masks in product(range(8),repeat=4):
        adj = [{j for j in range(3) if 1<<j & t} for t in masks]
        # Also test systems with surplus via an extra free slot per nonempty row.
        for graph,m in [(adj,3),([g|({3+i} if g and i%2 else set())
                                    for i,g in enumerate(adj)],7)]:
            answer = tight.matching_core(graph,m)
            def gap(rows):
                return len(rows)-len(set().union(*(graph[i] for i in rows)))
            sets = [s for k in range(5) for s in combinations(range(4),k)]
            if any(gap(s)>0 for s in sets):
                assert gap(answer)>0
            else:
                assert answer==set().union(*(s for s in sets if gap(s)==0))
            checked += 1
    print('all subset check on',checked,'matching systems')


def modular():
    rng = Random(88921)
    for j in range(300):
        m = 2+j%8
        equations = [tuple(rng.choice((-1,1))*rng.randint(1,3)
                           for _ in range(rng.randint(1,5))) for i in range(rng.randint(1,6))]
        cert = divisor.refute(equations,m)
        feasible = any(all((sum(t[x-1] if x>0 else 1-t[-x-1] for x in row)-1)%m==0
                           for row in equations) for t in product(range(m),repeat=3))
        assert bool(cert)!=feasible
        if cert:
            assert divisor.check(equations,m,cert)
    print('300 modular systems checked by enumeration, moduli 2 through 9')


def count_case():
    eqs,truth = encode([[{j} for j in range(3)] for i in range(4)])
    assert len(eqs)==30 and len(truth)==39
    factors,domains = compile_counts(eqs)
    rng = Random(911)
    for rep in range(10):
        names = dict(zip(domains,rng.sample(range(1000,5000),len(domains))))
        rows = [(q,a,b,rng.sample([names[x] for x in cols],q)) for q,a,b,cols in factors]
        rng.shuffle(rows)
        old = {names[x]:domains[x] for x in rng.sample(list(domains),len(domains))}
        if rep==0:
            assert exchange(rows,old)==old
        out,joined,proofs = tight.from_counts(rows,old)
        assert all(out[names[i]]=={7*int(t)} for i,t in enumerate(truth))
        assert len(proofs)==1 and len(list(bottlenecks(joined.values())))==1
    print('old count exchange 0/39, new pass 39/39 on ten shuffles, old capacity rule also succeeds after decoding')


def integration():
    for n,d in [(4,2),(5,2),(9,3)]:
        rows,truth = encode(cyclic(n,d))
        factors,domains = compile_counts(rows)
        assert exchange(factors,domains)==domains
        out = exchange(factors,domains,tight=True)
        if n==5:
            assert out==domains
        else:
            assert all(out[i]=={7*int(t)} for i,t in enumerate(truth))
        print('count exchange order',n,'old 0, new',sum(len(out[i])==1 for i in range(len(truth))),
              'of',len(truth))


def one_family(n,d,positive):
    raw,truth = encode(cyclic(n,d))
    groups,names = relabel(raw,Random(710+n),len(truth))
    fixed,j,records = tight.deductions(groups)
    assert len(records)==1 and not list(bottlenecks(j.values()))
    (guard,rows,cs),witness = records[0]
    assert len(cs)==d*n and len(rows)==n and all(len(c)==n for c in cs)
    core = canonical([(guard,)+g for g in rows+cs])
    if n<=9:
        period = from_groups(core)[abs(guard)][1]
        assert period==(1 if positive else d)
    if positive:
        assert not witness and not fixed
        # j=i supplies a transversal in these positive controls.
        assert all(len({((1+c)*i)%n for i in range(n)})==n for c in range(d))
    else:
        assert witness and len(fixed)==len(truth)
        assert all(fixed[abs(x)]==int(v==(x>0)) for x,v in zip(names,truth))
        assert not divisor.refute(core+((-guard,),),n//d)
    print('order',n,'directions',d,'groups',len(cs),'fixed',len(fixed),
          'verified modular coefficients',len(witness or {}))


def cutoff():
    tests = 0
    for n,d in [(4,2),(8,2),(9,3),(16,2)]:
        eqs,_ = encode(cyclic(n,d),split=False)
        groups = [tuple(x+1 for x in g) for g in eqs]
        learned,_ = tight.learn(groups)
        core = canonical(groups[:n]+learned+[(-1,)])
        for m in range(2,2*n+2):
            assert bool(divisor.refute(core,m))==(m%n==0)
            tests += 1
    print('modulus cutoff verified on',tests,'order/modulus pairs including composite moduli')


def controls():
    # Compare the output to the entire Boolean solution set, including
    # feasible ties and contradictory graphs on restricted lists.
    rng = Random(122)
    total = multi = 0
    for _ in range(160):
        k = rng.randint(3,5)
        options = [[set(rng.sample(range(8),rng.randint(1,2))) for j in range(3)]
                   for i in range(k)]
        raw,truth = encode(options,split=False)
        equations,names = relabel(raw,rng,len(truth))
        fixed,_,_ = tight.deductions(equations)
        def check(bits):
            assert all(fixed.get(abs(x),int(v==(x>0)))==int(v==(x>0))
                       for x,v in zip(names,bits))
        check(truth)
        found = False
        for sel in product(range(3),repeat=k):
            bits = [0]+[int(j==a) for a in sel for j in range(3)]
            rest = [1-bits[x]-bits[y] for x,y,z in raw[k:]]
            if min(rest,default=0)>=0:
                check(bits+rest)
                total += 1
                found = True
        multi += found
    print('160 randomized signed list systems, all off witnesses and',total,
          'active witnesses preserved across',multi,'multiple-solution cases')


def boundary():
    # Original cycle vertices 0..4, their copies 5..9, one apex.
    edges = [(i,(i+1)%5) for i in range(5)]
    edges += [(5+i,(i+k)%5) for i in range(5) for k in (1,-1)]
    edges += [(10,5+i) for i in range(5)]
    graph = [set() for _ in range(11)]
    for a,b in edges:
        graph[a].add(b)
        graph[b].add(a)
    assert all(not (graph[i]&graph[j]) for i,j in edges)
    assert not any(all(t[i]!=t[j] for i,j in edges) for t in product(range(3),repeat=11))
    lists = [[{(k,c) for k,e in enumerate(edges) if i in e} for c in range(3)]
             for i in range(11)]
    raw,truth = encode(lists)
    eqs,_ = relabel(raw,Random(433),len(truth))
    fixed,joined,proofs = tight.deductions(eqs)
    assert not fixed and not proofs
    print('11 vertices, 20 edges, unique off solution, no discovered tight count or shortage')


def strip_case(lists,seed,write=False,save=False):
    b = puzzle(lists)
    args,truth = scramble(b,seed)
    del b
    answer,joined,records = strip(*args,deduce=tight.deductions)
    assert answer==truth and len(records)==1 and not list(bottlenecks(joined.values()))
    (guard,rows,cs),weights = records[0]
    print('strip',len(lists),'rows, selected',len(rows),'resources',len(cs),
          'old whole count 0, recovered',len(answer),'of',len(truth))
    if not save:
        return
    path = Path(__file__).with_name('tight_proof.json')
    if write:
        path.write_text(json.dumps(records,separators=(',',':'))+'\n')
    (proof,saved), = json.loads(path.read_text())
    saved = {int(k):v for k,v in saved.items()}
    assert (guard,) in tight.replay(joined.values(),[(proof,saved)])
    bad = [proof[0],proof[1],proof[2]+[[proof[1][0][0],proof[1][0][1],0]]]
    for corrupt in [[(proof,{})],[(bad,saved)]]:
        try:
            tight.replay(joined.values(),corrupt)
        except ValueError:
            continue
        raise AssertionError('accepted corrupt proof')
    print('replayed saved proof, rejected two corruptions')


def grids():
    rng = Random(441193)
    live,units,al,cells,board = initial([0]*16)
    truth = [board(s) for s in covers(live,units,al)]
    for i in range(400):
        grid = [x if rng.random()<.3 else 0 for x in rng.choice(truth)]
        if i%2:
            grid[rng.randrange(16)] = rng.randint(1,4)
        valid_set = {t for t in truth if all(x in (0,y) for x,y in zip(grid,t))}
        live,units,al,cells,board = initial(grid)
        live,al,_ = tight.reduce_events(live,units,al,cells)
        assert {board(s) for s in covers(live,units,al)}==valid_set
        result = solve(grid,tight=True)
        if result['status']=='sat':
            assert result['grid'] in valid_set
        if result['status']=='unsat':
            assert not valid_set
    print('400 small grids, every solution set preserved')
    lines = Path(__file__).with_name('fresh.log').read_text().splitlines()[1:]
    old = new = removed = 0
    for s in list(EXAMPLES)+[line.split()[-2] for line in lines]:
        grid = list(map(int,s))
        live,units,al,cells,board = initial(grid)
        live,al = close(live,units,al)
        old += live.bit_count()==81
        after,_,_ = tight.reduce_events(live,units,al,cells)
        assert after
        removed += live.bit_count()-after.bit_count()
        if after.bit_count()==81:
            valid(board(after),grid)
            new += 1
    print('57 archived grids, pair-only solved',old,'after new pass',new,'extra removals',removed)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    matchings()
    modular()
    count_case()
    integration()
    controls()
    for n,d in [(5,2),(9,2),(7,3),(4,2),(8,2),(9,3),(16,2),(25,5),(27,3)]:
        one_family(n,d,n%d!=0)
    cutoff()
    boundary()
    strip_case(crowded(4),343)
    strip_case(cyclic(9,3),413,'--write' in sys.argv,True)
    grids()
