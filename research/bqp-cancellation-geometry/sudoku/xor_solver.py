"""One language: choose one vector per list so their XOR is the target.

Decision and witness only. A quotient need not preserve the NUMBER of witnesses.
"""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from itertools import combinations, product
from operator import xor

from parity_sets import basis
from .nonlinear import remainder
from . import xor_events, xor_moments
from .partners import filter_pairs
from .sudoku import bitlist


@dataclass
class Result:
    status: str
    indices: tuple | None
    stats: dict


def total(vectors):
    return reduce(xor,vectors,0)


def periods(values):
    """Translation stabilizer. Any shift takes the anchor to another member."""
    if len(values)<2 or len(values)%2:
        return ()
    a = next(iter(values))
    return basis(d for b in values if (d:=a^b) and all(x^d in values for x in values))


def closure(rows,target,k=2,reverse=False):
    """Compute the least closed quotient. Each record is a reversible operation."""
    records = []
    while True:
        active = [i for i,r in enumerate(rows) if len(r)>1]
        if reverse:
            active.reverse()
        found = False
        for size in range(1,min(k,len(active))+1):
            for block in combinations(active,size):
                choices = {total(v):v for v in product(*(rows[i] for i in block))}
                shift = periods(choices)
                if not shift:
                    continue
                records.append((target,block,choices,shift))
                target = remainder(target,shift)
                rows = tuple(tuple(sorted({remainder(x,shift) for x in r})) for r in rows)
                found = True
                break
            if found:
                break
        if not found:
            return rows,target,records


def lift(rows,values,records):
    """Recover preimages in reverse. Each map stores representatives for whole sums."""
    # Keep a representative from each earlier row for each final value. Reconstruct
    # intermediate row alphabets from the deterministic quotient maps.
    levels = []
    for _,_,_,shift in records:
        maps = [{remainder(x,shift):x for x in r} for r in rows]
        levels.append(maps)
        rows = tuple(tuple(m) for m in maps)
    for (target,block,choices,_),maps in zip(reversed(records),reversed(levels)):
        values = [m[x] for m,x in zip(maps,values)]
        delta = total(values)^target
        wanted = delta^total(values[i] for i in block)
        for i,x in zip(block,choices[wanted]):
            values[i] = x
    return tuple(values)


def capacity(rows,target):
    """Detect when popcount equality forces disjoint support, regardless of encoding."""
    maxima = [max(map(int.bit_count,r)) for r in rows]
    if sum(maxima)<target.bit_count():
        return None
    if sum(maxima)!=target.bit_count():
        return rows
    rows = [tuple(x for x in r if x.bit_count()==w and not x&~target)
            for r,w in zip(rows,maxima)]
    if not all(rows):
        return None
    # Each row and each target bit now requires exactly one chosen option.
    ids = []
    units = []
    cols = {b:0 for b in bitlist(target)}
    for i,r in enumerate(rows):
        group = 0
        for x in r:
            bit = 1<<len(ids)
            ids.append((i,x))
            group |= bit
            for b in bitlist(x):
                cols[b] |= bit
        units.append(group)
    units.extend(cols.values())
    live = (1<<len(ids))-1
    while True:
        old = live
        for group in units:
            possible = group&live
            if not possible:
                return None
            if not possible&(possible-1):
                i,x = ids[possible.bit_length()-1]
                live &= ~(units[i]^possible)
                for b in bitlist(x):
                    live &= ~(cols[b]^possible)
        if old==live:
            break
    if live.bit_count()<=400 and live.bit_count()>len(rows):
        allowed = {}
        for bit in bitlist(live):
            i,x = ids[bit.bit_length()-1]
            conflict = units[i]
            for b in bitlist(x):
                conflict |= cols[b]
            allowed[bit] = live&~conflict | bit
        live,_ = filter_pairs(live,units,allowed)
        if not live:
            return None
    return tuple(tuple(ids[b.bit_length()-1][1] for b in bitlist(live&g))
                 for g in units[:len(rows)])


def affine(rows,target):
    """An affine solution and a basis for the joint homogeneous kernel.

    Tags pack the local vectors. A pivot records how to realize its net XOR.
    """
    width = max(1,target.bit_length(),*(r[-1].bit_length() for r in rows))
    piv = {}
    directions = []
    point = [r[0] for r in rows]
    target ^= total(point)
    for i,r in enumerate(rows):
        for x in basis(a^r[0] for a in r):
            tag = x<<(width*i)
            while x:
                j = x.bit_length()-1
                if j not in piv:
                    piv[j] = x,tag
                    break
                v,t = piv[j]
                x,tag = x^v,tag^t
            if not x:
                directions.append(tag)
    tag = 0
    while target:
        j = target.bit_length()-1
        if j not in piv:
            return None
        v,t = piv[j]
        target,tag = target^v,tag^t
    local = [{} for _ in rows]
    mask = (1<<width)-1
    for i in range(len(rows)):
        point[i] ^= (tag>>(i*width))&mask
    for j,d in enumerate(directions):
        while d:
            i = ((d&-d).bit_length()-1)//width
            x = (d>>(i*width))&mask
            local[i][j] = x
            d ^= x<<(i*width)
    return point,local,len(directions)


def scores(rows,point,local):
    """Expected number of restrictions violated under uniform kernel bits."""
    active = []
    cost = []
    for r,a,changes in zip(rows,point,local):
        piv = basis(changes.values())
        options = tuple(x for x in r if not remainder(x^a,piv))
        active.append(options)
        cost.append(1-Fraction(len(options),1<<len(piv)))
    return tuple(active),cost


def round_point(rows,point,local,dimension):
    """Conditional expectations. Requires a strict initial cost below one."""
    affected = [[] for _ in range(dimension)]
    for i,changes in enumerate(local):
        for j in changes:
            affected[j].append(i)
    for j,indices in enumerate(affected):
        gain = Fraction(0)
        for i in indices:
            delta = local[i].pop(j)
            piv = basis(local[i].values())
            a = point[i]
            gain += Fraction(sum((not remainder(x^a^delta,piv)) -
                                 (not remainder(x^a,piv)) for x in rows[i]),1<<len(piv))
            local[i][j] = delta
        for i in indices:
            delta = local[i].pop(j)
            if gain>0:
                point[i] ^= delta
    return tuple(point)


def solve(groups,target=0,*,arity=2,search=True,pairs=True,trees=True,degree=1,max_terms=28,condition=True):
    """Return original option indices. No domain name or problem-specific callback."""
    original = tuple(tuple(r) for r in groups)
    if (type(arity) is not int or arity<0 or type(target) is not int or target<0
            or any(type(x) is not int or x<0 for r in original for x in r)):
        raise ValueError('expected nonnegative integer masks, target and arity')
    if type(degree) is not int or degree<0 or (max_terms is not None and
            (type(max_terms) is not int or max_terms<0)):
        raise ValueError('invalid degree or term budget')
    stats = Counter()
    if not all(original):
        return Result('unsat',None,{})
    initial = tuple(tuple(sorted(set(r))) for r in original)
    todo = [(initial,0)]
    while todo:
        rows,depth = todo.pop()
        stats['nodes'] += 1
        stats['depth'] = max(stats['depth'],depth)
        if pairs:
            rows = capacity(rows,target)
            if rows is None:
                continue
        # Keep the confluence theorem scoped to this pure quotient phase.
        before = rows
        rows,rhs,records = closure(rows,target,arity)
        stats['period_rank'] += sum(len(h) for _,_,_,h in records)
        values = None
        while True:
            system = affine(rows,rhs)
            if system is None:
                break
            point,local,dimension = system
            active,cost = scores(rows,point,local)
            if not all(active):
                break
            if rows!=active:
                stats['filtered'] += sum(map(len,rows))-sum(map(len,active))
                rows = active
                continue
            expected = sum(cost,Fraction(0))
            if depth==0:
                stats.setdefault('initial_cost',str(expected))
            if expected<1:
                values = round_point(rows,point,local,dimension)
                stats['rounded_bits'] += dimension
                break
            if trees:
                bound,edges,weights = xor_events.tree(rows,point,local,cost)
                if depth==0:
                    stats.setdefault('tree_cost',str(bound))
                if bound<1:
                    values = xor_events.round_tree(rows,point,local,dimension,edges)
                    stats['tree_bits'] += dimension
                    break
                if bound==1 and xor_events.exact(rows,point,local,edges,weights):
                    stats['tree_refutations'] += 1
                    break
            indices = [i for i,p in enumerate(cost) if p]
            if degree and (max_terms is None or
                    xor_moments.term_count(len(indices),degree)<=max_terms):
                result = xor_moments.polynomial(rows,point,local,indices,degree)
                if result is not None:
                    residual,probability = result
                    if depth==0:
                        stats['success_probability'] = str(probability)
                        stats['terms'] = len(residual)-1
                    stats['exact_unions'] += 1
                    if probability:
                        values = xor_moments.recover(rows,point,local,dimension,residual)
                    break
                if condition:
                    updated = xor_moments.prune(rows,point,local,indices,degree)
                    if updated is None:
                        stats['slice_refutations'] += 1
                        break
                    if updated!=rows:
                        stats['slice_deletions'] += sum(map(len,rows))-sum(map(len,updated))
                        rows = updated
                        continue
            if all(a in r for a,r in zip(point,rows)):
                values = tuple(point)
            elif search:
                # Branch in original coordinates. Splitting a non-singleton projected
                # row gives a genuine partition of the corresponding parent choices.
                i = min((i for i,c in enumerate(cost) if c),key=lambda i:(len(rows[i]),-cost[i]))
                buckets = {x:[] for x in rows[i]}
                for a in before[i]:
                    x = a
                    for _,_,_,h in records:
                        x = remainder(x,h)
                    if x in buckets:
                        buckets[x].append(a)
                stats['splits'] += 1
                for group in buckets.values():
                    todo.append((before[:i]+(tuple(group),)+before[i+1:],depth+1))
            else:
                return Result('unknown',None,dict(stats))
            break
        if values is not None:
            answer = lift(before,values,records)
            if total(answer)!=target:
                raise ArithmeticError('witness XOR mismatch')
            indices = tuple(r.index(x) for r,x in zip(original,answer,strict=True))
            return Result('sat',indices,dict(stats))
    return Result('unsat',None,dict(stats))
