"""Independent checks for relations inferred from anonymous choice conflicts."""
from copy import deepcopy
from itertools import combinations,permutations,product
import json
from pathlib import Path
from random import Random
import sys

from . import balance,borrow,borrow_family,capacity,global_counts as gc
from . import palette_relations as pr,palette_sets as ps,substitutions as sub,tight_family
from .palette_checks import arc_graph,feasible,rejects,shuffle,verified


def mixed(m,h=0,source=0):
    arcs = set(combinations(range(m+1),2))
    arcs.update((i,0) for i in range(1,m+1))
    arcs.discard((source,h))
    return arc_graph(arcs)


def sweeps():
    for k in (3,4,5,6):
        tail = (1<<(k//2))-1
        bound = tail*((1<<(k-k//2))-1)
        count = 0
        for m in range(bound,bound+(3 if k<6 else 2)):
            for h in range(m+1 if k<6 else 1):
                yes = m<=bound or (m==bound+1 and 1<=h<=m-tail)
                verified(mixed(m,h),k,1309+h,'sat' if yes else 'unsat')
                count += 1
        print(k,'colors, threshold',bound,'verified',count,'cases')


def deductions():
    saved = []
    for h in (0,2,4):
        rows,bad,proof = verified(mixed(4,h),3,1309+h,'sat' if h==2 else 'unsat')
        _,_,graph,_ = next(ps.phases.regions(rows,bad))
        cuts = next(pr.anchored(graph,ps.cover(graph)))
        if len(cuts[0][0])>len(cuts[0][1]):
            cuts = [(b,a) for a,b in cuts]
        if h==2:
            options = pr.profiles(cuts,3)
            facts = list(pr.implications(options))
            assert list(options)==[1] and facts.count((13,2))==1
            assert all(absent==1 for present,absent in facts if present!=13)
            assert pr.observed(cuts[0],cuts[1+facts.index((13,2))])==4
            print('One forced strict superset and three disjoint partners')
            continue
        if h==4:
            assert pr.profiles(cuts,3,joint=False) and not pr.profiles(cuts,3)
            print('Two references refute the last position, one leaves it open')
        level, = proof['levels']
        assert level['rule']=='relations'
        saved.append(dict(m=4,h=h,k=3,seed=1309+h,proof=proof))
        for length in (1,len(level['cuts'])-1):
            broken = deepcopy(proof)
            broken['levels'][0]['cuts'] = level['cuts'][:length]
            rejects(ps.replay,rows,bad,broken)
        left,right = level['cuts'][0]
        a,b = [proof['labels'][i][1][0] for i in (left[0],right[0])]
        corrupted = deepcopy(bad)
        corrupted[a].remove(b)
        corrupted[b].remove(a)
        rejects(ps.replay,rows,corrupted,proof)
    print('Two refutations replayed, six damaged records or inputs rejected')
    return saved


def strips():
    for m,h,active in [(3,0,True),(4,0,False),(4,3,True),(4,4,False)]:
        graph = mixed(m,h)
        data = borrow_family.options(graph,3)
        board = tight_family.puzzle(data)
        args,truth = capacity.scramble(board,673)
        del board
        def engine(equations):
            fixed,joined,proofs = gc.deductions(equations)
            if active:
                assert not fixed
                answer,links,records = sub.signed(equations,witness=True)
                assert 'palettes' in records[0][1]
                assert borrow.replay_guard(links.values(),*records[0])[0]=='sat'
                return answer,links,records
            proof = next(step for step in proofs if 'substitution' in step)
            assert 'palettes' in proof['substitution']
            assert gc.replay(tuple(joined.values()),[proof])[0].cap==0
            return fixed,joined,proofs
        answer,_,_ = balance.strip(*args,deduce=engine)
        holes,rows,cols = args
        assert answer.keys()==holes
        for (i,j),x in answer.items():
            rows[i].remove(x)
            cols[j].remove(x)
        assert not any(rows.values()) and not any(cols.values())
        changed = sum(answer[k]!=x for k,x in truth.items())
        assert bool(changed)==active
        print('Sudoku','m',m,'h',h,'verified',len(answer),'digits, changed',changed)


def signature(a,b,full):
    return sum(1<<i for i,c in enumerate((a&b,a&~b,b&~a,full&~(a|b))) if c)


def exhaustive():
    rng = Random(442)
    total = 0
    for k in (3,4):
        full = (1<<k)-1
        for trial in range(100):
            n = 1+trial%3
            size = rng.randrange(1,k)
            a = (1<<size)-1
            tags = {b:signature(a,b,full) for b in range(1,full)}
            wants = [rng.randrange(16) for _ in range(n)]
            exact = [set() for _ in wants]
            for pick in permutations(tags,n):
                if all(tags[b]&w==w for b,w in zip(pick,wants)):
                    for menu,b in zip(exact,pick):
                        menu.add(tags[b])
            assert pr.hall(wants,k,size)==(exact if all(exact) else None)

            # Arbitrary signed memberships. Check simultaneous realizability
            # row by row, including rows that witness more than two cuts.
            cuts = []
            while len(cuts)<=n:
                signs = [rng.randrange(3) for _ in range(6)]
                if 0 in signs and 1 in signs:
                    cuts.append(tuple({i for i,x in enumerate(signs) if x==s} for s in (0,1)))
            options = pr.profiles(cuts,k)
            for size in range(1,k):
                a = (1<<size)-1
                for pick in product(tags,repeat=n):
                    live = [full]*6
                    for (left,right),mask in zip(cuts,(a,)+pick):
                        for i in left:
                            live[i] &= mask
                        for i in right:
                            live[i] &= ~mask
                    if all(live):
                        total += 1
                        assert size in options
                        assert all(signature(a,b,full) in menu
                                   for b,menu in zip(pick,options[size]))
    assert total>0
    print('200 exact distinct-set comparisons, 200 signed systems,',total,'supported tuples retained')


def limit():
    graph = mixed(4,4,1)
    rows,bad,_ = shuffle(graph,3,99)
    assert not feasible(graph,3)
    assert ps.discover(rows,bad) is None and sub.run(rows,bad)[0]=='unknown'
    print('Missing interior pair (1,4), impossible, current pass unknown')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    exhaustive()
    saved = deductions()
    path = Path(__file__).with_name('relation_proof.json')
    content = json.dumps(saved,separators=(',',':'))+'\n'
    if '--write' in sys.argv:
        path.write_text(content)
    assert path.read_text()==content
    sweeps()
    strips()
    limit()
