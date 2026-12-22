"""Cross-check the compressed lift and replay the four parity deductions."""
from itertools import combinations
from pathlib import Path
from random import Random
from .arithmetic import Inconsistent, project
from .lift import products
from .sudoku import bitlist, singles, start, structure


def expanded(groups,forbidden):
    """Literal expanded lift. Give even the forbidden products their own columns."""
    ids = sorted(set().union(*groups))
    cols = {p:i for i,p in enumerate([(x,) for x in ids]+list(combinations(ids,2)))}
    rows = []
    for g in groups:
        rows.append(({cols[x,]:1 for x in g},1))
        for y in ids:
            row = {cols[y,]:-1}
            for x in g:
                j = cols[x,] if x==y else cols[tuple(sorted((x,y)))]
                row[j] = row.get(j,0)+1
            rows.append((row,0))
    for g in [*groups,*forbidden]:
        for x,y in combinations(g,2):
            rows.append(({cols[tuple(sorted((x,y)))]:1},0))
    p = project(len(cols),rows)
    return {k:p[i] for k,i in cols.items()}


def tiny():
    rng = Random(139918)
    def check(f,*args):
        try:
            return dict(f(*args))
        except Inconsistent:
            return None
    for _ in range(500):
        ids = list(range(rng.randint(2,9)))
        groups = [rng.sample(ids,rng.randint(1,len(ids))) for i in range(rng.randint(1,9))]
        active = sorted(set().union(*groups))
        forbidden = [p for p in combinations(active,2) if rng.randrange(15)==0]
        assert check(expanded,groups,forbidden)==check(products,groups,forbidden)
    print('500 compact vs expanded integer projections agree')


def binary(units,extra):
    """Independent GF(2) elimination of the original multiplied group equations."""
    _,cs = structure(9)
    ids = sorted(set().union(*units))
    cols = {p:i+1 for i,p in enumerate(
        [(x,) for x in ids]+[p for p in combinations(ids,2)
        if not cs[p[0].bit_length()-1]&p[1] and p not in extra])}
    def bit(x,y):
        key = (x,) if x==y or y is None else (min(x,y),max(x,y))
        return 1<<cols[key] if key in cols else 0
    piv = {}
    def remainder(r):
        while r and (k:=r.bit_length()-1) in piv:
            r ^= piv[k]
        return r
    for y in [None]+ids:
        for unit in units:
            row = (1 if y is None else bit(y,y)) ^ sum(bit(x,y) for x in unit)
            r = remainder(row)
            if r:
                piv[r.bit_length()-1] = r
    assert 0 not in piv
    return lambda p,c: remainder((1<<cols[p]) ^ c)==0


def puzzle30():
    s = Path(__file__).with_name('fresh.log').read_text().splitlines()[30].split()[-2]
    def label(x):
        i = x.bit_length()-1
        return f'r{i//81+1}c{i//9%9+1}={i%9+1}'
    n,v = start(tuple(map(int,s)))
    v = singles(n,v)
    gs,cs = structure(n)
    extra = set()
    odd_pairs = []
    for rnd in range(2):
        units = [tuple(bitlist(g&v)) for g in gs if (g&v).bit_count()>1]
        active = set().union(*units)
        extra = {p for p in extra if set(p)<=active}
        print('Candidates',v.bit_count(),'learned exclusions in force',len(extra))
        proves = binary(units,extra)
        for p,(c,g) in products(units,extra):
            if g==1:
                continue
            if g or len(p)==1:
                assert proves(p,c)
                print(tuple(map(label,p)), 'residue',c,'period',g,'GF(2) verified')
            if g:
                assert (c,g)==(1,2) and len(p)==2
                odd_pairs.append(p)
            if c:
                for x in p:
                    v &= ~gs[(x.bit_length()-1)//9] | x
            elif len(p)==1:
                v &= ~p[0]
            elif not cs[p[0].bit_length()-1]&p[1]:
                extra.add(p)
        v = singles(n,v)
    assert len(odd_pairs)==4 and all(1<<360 in p for p in odd_pairs)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('enable assertions')
    tiny()
    puzzle30()
