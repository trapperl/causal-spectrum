"""Compare transformation discovery with exhaustive maps and assignments."""
from collections import Counter
from itertools import combinations, product
from random import Random

from .transforms import (bitlist, reflections, repair, check_map, compress,
                         transform, compile_rows, total)
from .postpone_checks import edge_rows, solutions, valid
from .sudoku_checks import valid as valid_grid
from .sudoku import search, start
from .encodings_xor import sudoku
from .xor_checks import oracle
from .universal import run


def networks():
    rng = Random(39108)
    stats = Counter()
    for case in range(1000):
        n = rng.randrange(1,6)
        width = 2 if case%2 else 3
        groups = {i:((1<<rng.randint(1,width))-1)<<(3*i) for i in range(n)}
        allowed = {x:x for x in bitlist(sum(groups.values()))}
        for i,j in combinations(groups,2):
            for a,b in product(bitlist(groups[i]),bitlist(groups[j])):
                if rng.random()<.74:
                    allowed[a] |= b
                    allowed[b] |= a
        edges = [(a,b) for a,b in combinations(allowed,2) if allowed[a] & b]
        # Compare the set of reachable swaps at every row, including all
        # combinations that touch multiple rows. Use an independent pair test.
        possible = set()
        candidates = [[{}]+[{a:b,b:a} for a,b in combinations(bitlist(g),2)]
                      for g in groups.values()]
        for parts in product(*candidates):
            f = {a:b for part in parts for a,b in part.items()}
            if all(allowed[f.get(a,a)] & f.get(b,b) for a,b in edges):
                possible.update(f.items())
            stats['permutations'] += 1
        got = {ab for f in reflections(groups,allowed) for ab in f.items()}
        assert got==possible
        if width==2:
            for g in groups.values():
                for a in bitlist(g):
                    for b in bitlist(g ^ a):
                        sources = list(bitlist(allowed[a] ^ a))
                        choices = [list(bitlist(next(h for h in groups.values() if x & h)))
                                   for x in sources]
                        good = False
                        for outputs in product(*choices):
                            f = dict(zip(sources,outputs))
                            f[a] = b
                            if all(allowed[f[x]] & f[y] for x,y in edges if x in f and y in f):
                                good = True
                                break
                        assert (repair(groups,allowed,a,b) is not None)==good
                        stats['binary_seeds'] += 1

        def audit(gs,al,kind,a,mapping):
            assert check_map(gs,al,mapping,a)
            for original in solutions(gs,gs,al):
                if a not in original:
                    continue
                after = tuple(mapping.get(x,x) for x in original)
                assert a not in after and valid(after,al)
                stats['images'] += 1
        result = compress(groups,allowed,Counter(),audit=audit)
        truth = any(solutions(groups,groups,allowed))
        assert truth==(result is not None and any(solutions(result[0],*result)))
    print('1000 networks',dict(stats))


def raw():
    rng = Random(45098)
    c = Counter()
    for _ in range(1500):
        size = 1<<rng.randrange(1,7)
        rows = tuple(tuple(rng.choices(range(size),k=rng.randint(1,5)))
                     for i in range(rng.randrange(7)))
        target = rng.randrange(size)
        r = transform(rows,target)
        c[r.status] += 1
        if r.status!='unknown':
            assert (target in oracle(rows))==(r.status=='sat')
        if r.status=='sat':
            assert total(row[i] for row,i in zip(rows,r.indices,strict=True))==target
    print('1500 XOR controls',dict(c))


def example():
    grid = tuple(map(int,'0004000000030020'))
    p = sudoku(grid)
    rows = tuple(tuple(sorted(r)) for r in p.rows)
    groups,allowed,decode = compile_rows(rows,p.target)
    # In an exact cover, decoding merely recovers row labels. Use arbitrary
    # (possibly conflicting) choices for the other rows to read each label.
    defaults = sum(g & -g for g in groups.values())
    labels = {}
    for i,g in groups.items():
        for x in bitlist(g):
            value = decode((defaults & ~g) | x)[i]
            labels[x] = (i,p.labels[i][p.rows[i].index(value)])
    proofs = []
    def save(gs,al,kind,a,f):
        proofs.append((kind,a,f))
        if len(proofs)==1:
            assert kind=='repair' and not check_map(gs,al,f)
            assert not check_map(gs,al,{a:f[a]},a)
            assert labels[a]==(0,3) and labels[f[a]]==(0,1)
    result = transform(rows,p.target,audit=save)
    assert result.status=='sat'
    # Only now enumerate, independently of map discovery.
    boards = set(search(*start(grid),limit=300))
    assert len(boards)==6
    print('three clues',len(boards),'solutions')
    for kind,a,f in proofs:
        i,d = labels[a]
        changes = {labels[x]:labels[y][1] for x,y in f.items()}
        updated = set()
        for board in boards:
            if board[i]==d:
                board = tuple(changes.get((j,v),v) for j,v in enumerate(board))
            valid_grid(board,grid)
            assert board in boards
            updated.add(board)
        boards = updated
        assert all(board[i]!=d for board in boards)
        print(kind,'seed',labels[a],'moves',changes,'remaining',len(boards))
    assert len(boards)==1 and p.decode(result) in boards
    print('survivor',p.decode(result))
    q = run({'kind':'sudoku','grid':grid},transforms=True,search=False)
    assert q['witness']==p.decode(result)


def stress():
    pairs = list(combinations(range(5),2))
    edges = [(i,j) for i,j in combinations(range(10),2) if not set(pairs[i]) & set(pairs[j])]
    for n,es in [(10,edges),(4,list(combinations(range(4),2)))]:
        rows = edge_rows(n,es)
        for on in (False,True):
            r = transform(rows,swaps=on,repairs=on)
            assert r.status==('unknown' if not on else 'sat' if n==10 else 'unsat')
            if r.status=='sat':
                assert all(r.indices[i]!=r.indices[j] for i,j in es)
            print('direct graph',n,on,r.status,r.stats)
    for removed in (2,3,4):
        g = tuple(x if x>removed else 0 for x in
                  (1+(i*3+i//3+j)%9 for i in range(9) for j in range(9)))
        p = sudoku(g)
        for sw,rp in [(False,False),(True,False),(False,True),(True,True)]:
            r = transform(p.rows,p.target,swaps=sw,repairs=rp)
            assert r.status!='unsat'
            if r.status=='sat':
                valid_grid(p.decode(r),g)
            print('9x9 removed digits',removed,'swaps',sw,'repairs',rp,r.status,r.stats)
    for n in (4,9):
        grid = (0,)*(n*n)
        p = sudoku(grid)
        def audit(gs,al,kind,a,f):
            if not audit.seen:
                assert kind=='swap' and len(f)==2*n*n
                audit.seen = True
        audit.seen = False
        r = transform(p.rows,p.target,audit=audit)
        assert audit.seen and r.status!='unsat'
        if r.status=='sat':
            valid_grid(p.decode(r),grid)
        print('empty',n,r.status,r.stats,flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    networks()
    raw()
    example()
    stress()
