"""Small exhaustive checks of alphabet reconstruction and tuple event compilation."""
from dataclasses import replace
from itertools import product
from random import Random
from collections import Counter

from .alphabets import compile_tables,verify_encoding,valid,events,event_pass,discover
from .sudoku import bitlist


def feasible(sizes,data):
    return {x for x in product(*map(range,sizes)) if valid(sizes,data,x)}


def check_events(sizes,data,share):
    live,groups,compat,decode,_,_ = events(sizes,data,share=share)
    out = set()
    for xs in product(*(bitlist(g & live) for g in groups)):
        chosen = 0
        for x in xs:
            chosen |= x
        if all((chosen & g).bit_count()==1 for g in groups) and all(
                not chosen & ~compat[x] for x in xs):
            out.add(decode(chosen))
    # The compiler assigns zero on unconstrained variables.
    return out


def examples():
    for n in (5,8,11):
        rng = Random(314+n)
        hidden = [rng.sample([0,0,1,2],4) for _ in range(n)]
        for code in hidden:
            if code[0]+code[3]==code[1]+code[2]:
                code[0],code[1]=code[1],code[0]
        secret = [rng.randrange(3) for _ in range(n)]
        data = []
        for i in range(n):
            scope = (i,(i+1)%n,(i+2)%n)
            rhs = sum(secret[j] for j in scope)%3
            allowed = [t for t in product(range(2),repeat=6)
                       if sum(hidden[j][2*t[2*k]+t[2*k+1]]
                              for k,j in enumerate(scope))%3==rhs]
            data.append((tuple(y for j in scope for y in (2*j,2*j+1)),allowed))
        sizes = [2]*(2*n)
        enc = compile_tables(sizes,data)
        assert verify_encoding(sizes,data,enc)
        assert enc.sizes==(3,)*n
        for j,s in enumerate(enc.symbols):
            assert all(len({hidden[j][2*x+y] for x,y in group})==1 for group in s.classes)
        bad = replace(enc,symbols=(replace(enc.symbols[0],tests=()),)+enc.symbols[1:])
        assert not verify_encoding(sizes,data,bad)
        assert not verify_encoding(sizes,data,replace(enc,tables=()))
        out = discover(sizes,data)
        assert out['stage']=='alphabet' and out['status']=='sat'
        assert valid(sizes,data,out['answer'])
        print('development',n,'before unknown, after',out['status'],out['alphabet'])
        if n==5:
            print('first block',enc.symbols[0])


def controls():
    rng = Random(634201)
    counts = Counter()
    for case in range(1000):
        n = rng.randrange(6)
        sizes = tuple(rng.randint(1,3) for _ in range(n))
        data = []
        for k in range(rng.randint(0,5)):
            scope = tuple(rng.sample(range(n),rng.randint(0,min(n,4))))
            all_rows = list(product(*(range(sizes[i]) for i in scope)))
            rows = rng.sample(all_rows,rng.randint(int(case%10!=0),min(len(all_rows),5)))
            data.append((scope,rows))
        truth = feasible(sizes,data)
        involved = {i for scope,_ in data for i in scope}
        canonical = {t for t in truth if all(t[i]==0 for i in range(n) if i not in involved)}
        enc = compile_tables(sizes,data)
        assert verify_encoding(sizes,data,enc)
        if enc is None:
            assert not truth
        else:
            expanded = set()
            for solution in feasible(enc.sizes,enc.tables):
                assert enc.decode(solution) in truth
                for patterns in product(*(s.classes[j] for s,j in zip(enc.symbols,solution))):
                    row = [0]*n
                    for s,values in zip(enc.symbols,patterns):
                        for i,x in zip(s.positions,values):
                            row[i] = x
                    expanded.add(tuple(row))
            assert expanded==canonical
        for share in [False,True]:
            assert check_events(sizes,data,share)==canonical
            status,answer,_ = event_pass(sizes,data,share=share,trials=4)
            if status=='sat':
                assert answer in truth
            if status=='unsat':
                assert not truth
        result = discover(sizes,data,trials=4)
        if result['status']=='sat':
            assert result['answer'] in truth
        if result['status']=='unsat':
            assert not truth
        counts[result['stage'],result['status']] += 1
    print('1000 enumerated networks',dict(counts))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    examples()
    controls()
