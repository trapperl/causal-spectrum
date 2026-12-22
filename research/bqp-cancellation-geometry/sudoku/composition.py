"""Discover Boolean operations on partial cell addresses and join their answers."""
from collections import defaultdict
from functools import cache
from itertools import combinations, product
from math import isqrt
import json
import sys

from . import arithmetic, bands, partners
from .sudoku import bitlist, read, start, structure


@cache
def plans(b):
    """Infer address projections and truth tables from individual exact-one units."""
    if b<2:
        return ()
    n = b*b
    cells = list(product(range(b),repeat=4))
    found = []
    for family in range(1,4):
        # All other units of this family are copies with different fixed indices.
        unit = structure(n)[0][family*n*n]
        positions = [cells[(v.bit_length()-1)//n] for v in bitlist(unit)]
        axes = [j for j,col in enumerate(zip(*positions)) if len(set(col))>1]
        # Each flag asks if the chosen location agrees on a proper subset of
        # the varying axes. Retain all constants of this unit in the address.
        parts = [p for k in range(1,len(axes)) for p in combinations(axes,k)]
        for p,q in combinations(parts,2):
            rows = set()
            for x,y in product(positions,repeat=2):
                a,c = (int(all(x[i]==y[i] for i in part)) for part in (p,q))
                rows.add((a,c,int(x==y)))
            for t in range(16):
                if all((t>>(2*a+c)&1)==val for a,c,val in rows):
                    found.append((family,p,q,t))
    return tuple(found)


def buckets(unit,n,axes):
    """Partition one digit unit by the values visible to a projection."""
    b = isqrt(n)
    parts = defaultdict(int)
    for v in bitlist(unit):
        row,col = divmod((v.bit_length()-1)//n,n)
        pos = divmod(row,b)+divmod(col,b)
        parts[tuple(pos[i] for i in axes)] |= v
    return tuple(parts.values())


def projections(n,live):
    groups = structure(n)[0]
    for family,p,q,_ in plans(isqrt(n)):
        for index in range(family*n*n,(family+1)*n*n):
            unit = groups[index]
            if (unit&live).bit_count()<=2:
                continue
            for axes in (p,q):
                sides = sorted(u&live for u in buckets(unit,n,axes) if u&live)
                if len(sides)==2:
                    yield (index,axes),tuple(sides)


def contexts(sides,allowed):
    out = []
    for side in sides:
        mask = 0
        for v in bitlist(side):
            mask |= allowed[v]
        out.append(mask)
    return tuple(sorted(out))


def shortlist(n,live,allowed,limit):
    """Rank by total surviving support. Keep all ties at the cutoff."""
    seen = {}
    for name,sides in projections(n,live):
        key = contexts(sides,allowed)
        seen.setdefault(key,(sum(x.bit_count() for x in key),name,sides))
    rows = sorted(seen.values())
    if limit<=0 or not rows:
        return len(rows),[]
    cutoff = rows[min(limit,len(rows))-1][0]
    return len(rows),[row for row in rows if row[0]<=cutoff]


def lift(n,live,allowed,questions,links):
    """Each link is a new exact-one unit for the joint outcomes of two questions."""
    groups = [g&live for g in structure(n)[0]]
    rows = allowed.copy()
    base = live
    for left,right in links:
        choices = {}
        for a,b in product(questions[left],questions[right]):
            possible = 0
            for i in bitlist(a):
                for j in bitlist(b&rows[i]):
                    possible |= rows[i]&rows[j]
            if possible:
                v = 1<<live.bit_length()
                live |= v
                choices[v] = possible
        if not choices:
            return 0,{},(live^base).bit_count()
        groups.append(sum(choices))
        for v,possible in choices.items():
            rows[v] = possible|v
            for w in bitlist(possible):
                rows[w] |= v
    out,rows = partners.filter_pairs(live,groups,rows)
    out &= base
    return out,{v:rows[v]&out for v in bitlist(out)},(live^base).bit_count()


def verify(puzzle,answer):
    n,b = bands.shape(puzzle)
    if (len(answer)!=len(puzzle) or any(type(x)!=int or not 1<=x<=n for x in answer)
            or any(d and d!=x for d,x in zip(puzzle,answer))
            or bands.masks(answer,n,b) is None):
        raise ValueError('invalid completion')


def recover(answer,b,plan):
    """Extract the two categorical tables and reconstruct all cells via the learned gate."""
    family,p,q,gate = plan
    n = b*b
    out = [0]*len(answer)
    tables = [[],[]]
    for unit in structure(n)[0][family*n*n:(family+1)*n*n]:
        flags = []
        for table,axes in zip(tables,(p,q)):
            parts = buckets(unit,n,axes)
            idx, = [j for j,part in enumerate(parts)
                    if any(answer[(v.bit_length()-1)//n]==(v.bit_length()-1)%n+1
                           for v in bitlist(part))]
            table.append(idx)
            flags.append(parts[idx])
        for v in bitlist(unit):
            slot = 2*bool(flags[0]&v)+bool(flags[1]&v)
            if gate>>slot&1:
                pos,d = divmod(v.bit_length()-1,n)
                if out[pos]:
                    raise ArithmeticError('gate collision')
                out[pos] = d+1
    if tuple(out)!=tuple(answer):
        raise ArithmeticError('invalid factorization')
    return tables


def run(puzzle,limits=(16,24),*,global_counts=False):
    """Forget temporary joint events but keep every exclusion between placements."""
    n,b = bands.shape(puzzle)
    live,allowed = partners.support(*start(puzzle))
    stats = dict(base=live.bit_count(),rounds=[])
    if global_counts and live and not read(n,live):
        from .balance import reduce_events
        from .global_counts import deductions
        live,allowed,detail = reduce_events(live,structure(n)[0],allowed,deduce=deductions)
        stats['global_counts'] = detail
    for limit in limits:
        while live and not read(n,live):
            count,rows = shortlist(n,live,allowed,limit)
            if len(rows)<2:
                break
            qs = [sides for _,_,sides in rows]
            links = list(combinations(range(len(qs)),2))
            out,new,added = lift(n,live,allowed,qs,links)
            stats['rounds'].append(dict(limit=limit,available=count,selected=len(rows),
                                        links=len(links),added=added,remaining=out.bit_count(),
                                        support=sum(mask.bit_count() for mask in new.values())))
            if new==allowed and out==live:
                break
            live,allowed = out,new
    stats['remaining'] = live.bit_count()
    answer = read(n,live)
    if answer:
        verify(puzzle,answer)
    return live,stats


def solve(puzzle,limits=(16,24),*,global_counts=False):
    n,b = bands.shape(puzzle)
    live,stats = run(puzzle,limits,global_counts=global_counts)
    answer = read(n,live)
    result = dict(status='unknown' if live else 'unsat',stats=stats)
    if answer:
        result.update(status='unique',grid=answer)
        if b>1:
            plan = plans(b)[0]
            result.update(plan=plan,tables=recover(answer,b,plan))
    return result


def additive_classes(answer):
    """Finest digit partition possible for sums in any abelian group."""
    n,b = bands.shape(answer)
    verify(answer,answer)
    def contrasts():
        for point in product(range(1,b),repeat=4):
            row = defaultdict(int)
            for a,i,s,j in product(*[(0,x) for x in point]):
                digit = answer[((a*b+i)*b+s)*b+j]
                if digit!=1:
                    row[digit] += (-1)**sum(map(bool,(a,i,s,j)))
            yield row,0
    pivots = sorted(arithmetic.triangular(contrasts()).items())
    classes = defaultdict(list)
    for d in range(1,n+1):
        v = {d:1} if d!=1 else {}
        for k,(row,_) in pivots:
            arithmetic.add(v,row,-(v.get(k,0)//row[k]))
        classes[tuple(sorted(v.items()))].append(d)
    return list(classes.values())


def compact(puzzle,limit=16):
    """Shorten a successful one-round proof, without relying on a known answer."""
    n,live = start(puzzle)
    live,allowed = partners.support(n,live)
    if not live or read(n,live):
        return
    _,rows = shortlist(n,live,allowed,limit)
    questions = [s for _,_,s in rows]
    links = list(combinations(range(len(rows)),2))
    def works(items):
        return bool(read(n,lift(n,live,allowed,questions,items)[0]))
    if not works(links):
        return
    width = len(links)//2
    while width:
        i = 0
        while i<len(links):
            fewer = links[:i]+links[i+width:]
            if works(fewer):
                links = fewer
            else:
                i += width
        width //= 2
    ids = sorted({i for link in links for i in link})
    return dict(questions=[rows[i][1] for i in ids],
                links=[(ids.index(i),ids.index(j)) for i,j in links])


def replay(puzzle,proof):
    """Rebuild each partition from a Sudoku unit. No ranking or answer input."""
    n,live = start(puzzle)
    live,allowed = partners.support(n,live)
    lookup = dict(projections(n,live))
    questions = []
    for index,axes in proof['questions']:
        name = index,tuple(axes)
        if name not in lookup:
            raise ValueError('not an available question')
        questions.append(lookup[name])
    links = proof['links']
    if any(type(i)!=int or type(j)!=int or not 0<=i<j<len(questions) for i,j in links):
        raise ValueError('invalid joint question')
    out,_,_ = lift(n,live,allowed,questions,links)
    answer = read(n,out)
    if not answer:
        raise ValueError('incomplete proof')
    verify(puzzle,answer)
    return answer


if __name__=='__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--global-counts',action='store_true',
                        help='try recursive capacity bounds before joint questions')
    args = parser.parse_args()
    print(json.dumps(solve(json.load(sys.stdin),global_counts=args.global_counts)))
