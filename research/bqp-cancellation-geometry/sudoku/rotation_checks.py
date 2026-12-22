"""Blind cyclic discovery, independent upper bounds and end-to-end Sudoku replay."""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
import sys
from unittest.mock import patch

from . import balance,borrow,joint,odd_layers as odd,phases,rotation
from .capacity import scramble
from .joint_checks import graph
from .joint_family import disjoint
from .odd_checks import brute,cart,cycle,relabel
from .phase_checks import rejects
from .phase_family import board,petersen


def twisted(q,t,r,reflection=False):
    rows = [(i*q+x,i*q+(x+1)%q) for i in range(t) for x in range(q)]
    links = [(i*q+x,(i+1)*q+x) for i in range(t-1) for x in range(q)]
    seam = [((t-1)*q+x,((-x if reflection else x)+r)%q) for x in range(q)]
    return q*t,rows+links+seam


def possible(h,q):
    """Independent tiny-instance oracle. Fix the global shift by setting vertex 0 to 0."""
    return any(rotation.cyclic(h,q,(0,)+xs) for xs in product(range(q),repeat=len(h)-1))


def small():
    rng = Random(8301)
    hits = 0
    for _ in range(400):
        n = rng.randrange(3,8)
        h = graph((n,[e for e in combinations(range(n),2) if rng.random()<.45]))
        parts,best = brute(h)
        rec = rotation.discover(h)
        if not parts:
            assert rec is None
            continue
        q = min(odd.distances(h,i)[2*i+1] for i in range(n))
        assert bool(rec)==possible(h,q)
        if rec:
            hits += 1
            assert rec['modulus']==q and rotation.cyclic(h,q,rec['values'])
            offset,out = rotation.choose(q,rec['values'])
            assert all(not h[i]&out for i in out) and len(out)<=best
            assert q*len(out)>=(q//2)*n
    assert not rotation.discover(graph(petersen()))
    print('400 small graphs checked against exhaustive search,',hits,'cyclic maps, Petersen rejected')
    for _ in range(200):
        d,q = rng.randrange(1,8),rng.choice([3,5,7,9])
        loops = [tuple((j,rng.randint(-9,9)) for j in range(d)) for _ in range(rng.randrange(5))]
        def valid(s):
            return all(sum(s[j]*a for j,a in loop)%q==0 for loop in loops)
        s = rotation.signs(d,q,loops,1<<d)
        assert (s is not None)==any(valid(z) for z in product((-1,1),repeat=d))
        assert s is None or valid(s)
    print('200 random winding systems checked against every sign assignment')


def all_small_optima():
    # Compare sets, not only the predicted count, against direct row enumeration.
    for q in (5,7):
        h = graph(cart(cycle(q),cycle(q)))
        masks = [a for a in range(1<<q) if a.bit_count()==q//2 and not
                 (a & ((a<<1)|(a>>(q-1))))]
        def visit(rows):
            if len(rows)==q:
                if not rows[-1]&rows[0]:
                    yield frozenset(i for i in range(q*q) if rows[i//q]>>(i%q)&1)
                return
            for a in masks:
                if not rows or not rows[-1]&a:
                    yield from visit(rows+[a])
        truth = set(visit([]))
        rec = rotation.discover(h)
        assert {s for _,_,s in rotation.optimal_sets(h,rec)}==truth
        print(q,'by',q,'row enumeration agreed on all',len(truth),'optima')


def powers():
    for q,d in [(5,1),(5,3),(7,3),(9,2),(15,2),(17,2),(21,2)]:
        data = cycle(q)
        for _ in range(d-1):
            data = cart(data,cycle(q))
        h = relabel(data,901+q+d)
        rec = rotation.discover(h)
        assert rec['modulus']==q and rec['dimension']==d and rec['periods']==[q]*d
        assert rec['orbits']==d*q**(d-1)
        assert len(rotation.translations(h,rec))==d
        best = (q//2)*q**(d-1)
        assert len(rotation.witness(h))==best
        answers = {s for _,_,s in rotation.optimal_sets(h,rec)}
        assert len(answers)==q*2**(d-1)
        assert all(len(s)==best and all(not h[v]&s for v in s) for s in answers)
        print(q,'positions,',d,'dimensions,',len(h),'vertices, constructed',best)
    for seed in range(10):
        h = relabel(cart(cycle(17),cycle(17)),seed)
        rec = rotation.discover(h)
        moves = rotation.translations(h,rec)
        _,out = rotation.choose(17,rec['values'])
        assert len(out)==136
        for move in moves:
            current = out
            for k in range(1,18):
                current = {move[i] for i in current}
                assert all(not h[v]&current for v in current)
                assert (current==out)==(k==17)
    print('10 scrambled 17 by 17 inputs, both unit translations preserved every edge')


def seams():
    for q,t in [(5,5),(5,6),(7,10),(9,9),(9,12),(17,17),(17,19)]:
        for r in range(q):
            h = relabel(twisted(q,t,r),q*100+t*10+r)
            rec = rotation.discover(h)
            assert rec['modulus']==q and len(rotation.choose(q,rec['values'])[1])==t*(q//2)
            if q<t or r:
                assert rec['dimension']==t+1
        print(q,'by',t,'all',q,'seam shifts solved, maximum',t*(q//2))
    for q,t,r in [(7,9,1),(17,18,2),(17,19,4)]:
        h = relabel(twisted(q,t,r,True),243)
        assert rotation.discover(h) is None
        parts = odd.layers(h)
        best = t*(q//2)
        cert = odd.refute(h,parts,best+1,joint.capacity)
        assert odd.check(h,best+1,cert,joint.verified_bound)
        out = odd.witness(h,parts,best,joint.capacity)
        assert len(out)==best and all(not h[v]&out for v in out)
        print(q,'by',t,'reflected seam, global coordinate failed, local rotations constructed',best)


def example(write):
    # The solver sees the shuffled conflict graph. No row, column or point labels survive.
    n,edges = cart(cycle(17),cycle(17))
    Random(133).shuffle(edges)
    g = graph(disjoint(edges))
    bags = joint.groups(g)
    h = joint.missing(len(g),bags)
    assert len(h)==n==289
    record = rotation.discover(h)
    moves = rotation.translations(h,record)
    offset,out = rotation.choose(record['modulus'],record['values'])
    assert len(out)==136
    all_sets = {s for _,_,s in rotation.optimal_sets(h,record)}
    assert len(all_sets)==34
    for s in all_sets:
        template = joint.cover(g,153,[b for i,b in enumerate(bags) if i not in s])
        phases.verify(g,153,template)
    print('all 34 optimal omission sets lift to verified 153-label assignments')
    proof = joint.discover(g,152,bags)
    assert joint.checked(g,152,proof) and not joint.checked(g,153,proof)
    template = joint.layer_cover(g,153,bags)
    phases.verify(g,153,template)
    assert len(set(template))==153
    damaged = deepcopy(record)
    damaged['coordinates'][1] = damaged['coordinates'][0]
    rejects(rotation.translations,h,damaged)
    damaged = deepcopy(record)
    damaged['values'][1] = damaged['values'][next(iter(h[1]))]
    rejects(rotation.translations,h,damaged)
    data = dict(edges=[[i,j] for i,nb in enumerate(h) for j in sorted(nb) if i<j],
                record=record,offset=offset,upper=proof)
    path = Path(__file__).with_name('Rotation.html')
    source = path.read_text()
    begin,end = 'id="instance">','</script>'
    prefix,suffix = source.split(begin,1)
    saved,suffix = suffix.split(end,1)
    if write:
        saved = json.dumps(data,separators=(',',':'))
        path.write_text(prefix+begin+saved+end+suffix)
    replay = json.loads(saved)
    assert replay==json.loads(json.dumps(data))
    assert joint.checked(g,152,replay['upper'])
    assert rotation.translations(h,replay['record'])==moves
    print(len(g),'conflict rows,',len(bags),'groups,',record['orbits'],
          'orientations, periods',record['periods'],'refuted 152, constructed 153')
    print('saved chart verified, corrupted coordinates and corrupted phase rejected')


def strip():
    data = disjoint(cart(cycle(7),(2,[(0,1)]))[1])
    args,truth = scramble(board(data,8),2227)
    found = []
    actual = rotation.witness
    def observe(h,parts):
        picked = actual(h,parts)
        found.append(len(picked) if picked else 0)
        return picked
    with patch.object(rotation,'witness',observe):
        ans,joined,certs = balance.strip(*args,deduce=joint.construct)
    assert found==[6] and len(certs)==1 and ans.keys()==truth.keys() and ans!=truth
    guard,record = certs[0]
    assert borrow.replay_guard(tuple(joined.values()),guard,record)[0]=='sat'
    holes,rows,cols = args
    left,right = defaultdict(set),defaultdict(set)
    for (i,j),v in ans.items():
        assert v not in left[i] and v not in right[j]
        left[i].add(v)
        right[j].add(v)
    assert left==rows and right==cols
    print('compressed Sudoku, cyclic witness, verified',len(ans),'missing digits,',
          sum(v!=truth[p] for p,v in ans.items()),'changed, replayed')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    small()
    all_small_optima()
    powers()
    seams()
    example('--write' in sys.argv)
    strip()
