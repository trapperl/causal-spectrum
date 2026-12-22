"""Discover when a row can be filled in last. No domain tags or recursive search."""
from collections import Counter
from functools import reduce
from itertools import combinations
from operator import or_

from .postpone_cycle import cycles, certifies, restore
from .partners import filter_pairs
from .sudoku import bitlist
from .xor_solver import Result, capacity, total


def compile_rows(rows, target, trials=0, stats=None):
    """Return binary domains/compatibility and a decoder, False for contradiction.

    Recognize exact covers, or eliminate disjoint auxiliary rows when the
    remaining tests have at most two arguments each. None means unsupported.
    """
    width = sum(max(map(int.bit_count, r)) for r in rows)
    if width < target.bit_count():
        return False
    exact = width == target.bit_count()
    if exact:
        rows = capacity(rows, target)
        if rows is None:
            return False
    masks = [reduce(or_, r, 0) for r in rows]
    if target & ~reduce(or_, masks, 0):
        return False
    aux = {}
    if not exact:
        # Treat a sparse list as a function of all other contributions
        # on its bits. Require disjoint output coordinates.
        occupied = 0
        for i, mask in enumerate(masks):
            if not mask or occupied & mask:
                continue
            near = [j for j, m in enumerate(masks) if i != j and mask & m]
            if len(near) <= 2:
                aux[i] = mask, near
                occupied |= mask
    keep = [i for i in range(len(rows)) if i not in aux]
    ids = {}
    groups = {}
    for i in keep:
        groups[i] = 0
        for v in rows[i]:
            a = 1 << len(ids)
            ids[a] = i, v
            groups[i] |= a
    live = sum(groups.values())
    allowed = {a:(live ^ groups[i]) | a for a,(i,_) in ids.items()}

    def require(scope, mask, options):
        nonlocal live
        if not scope:
            return target & mask in options
        if len(scope) == 1:
            for a in bitlist(groups[scope[0]]):
                if (target ^ ids[a][1]) & mask not in options:
                    live &= ~a
        else:
            i,j = scope
            for a in bitlist(groups[i]):
                for b in bitlist(groups[j]):
                    if (target ^ ids[a][1] ^ ids[b][1]) & mask not in options:
                        allowed[a] &= ~b
                        allowed[b] &= ~a
        return True

    if exact:
        for a,b in combinations(ids,2):
            if ids[a][1] & ids[b][1]:
                allowed[a] &= ~b
                allowed[b] &= ~a
    else:
        for i,(mask,near) in aux.items():
            if not require(near,mask,rows[i]):
                return False
        for bit in bitlist(reduce(or_,masks,0) & ~occupied):
            scope = [i for i in keep if masks[i] & bit]
            if len(scope)>2:
                return None
            if not require(scope,bit,(0,)):
                return False

    if exact and trials and any(g.bit_count()>1 for g in groups.values()):
        # Recover the redundant exact-one columns before removing any row.
        columns = {b:0 for b in bitlist(target)}
        for a,(_,v) in ids.items():
            for b in bitlist(v):
                columns[b] |= a
        units = list(groups.values()) + list(columns.values())
        count = 0
        while count<trials:
            live,allowed = filter_pairs(live,units,{x:allowed[x] & live for x in bitlist(live)})
            if not live:
                return False
            todo = sorted({g & live for g in units if (g & live).bit_count()>1},
                          key=lambda g:(g.bit_count(),g))
            for x in dict.fromkeys(x for g in todo for x in bitlist(g)):
                if count==trials:
                    break
                count += 1
                if stats is not None:
                    stats['trials'] += 1
                mask = allowed[x] & live
                if not filter_pairs(mask,units,{y:allowed[y] & mask for y in bitlist(mask)})[0]:
                    live ^= x
                    break
            else:
                break
        if not live:
            return False

    def decode(chosen):
        values = dict(ids[a] for a in bitlist(chosen))
        for i,(mask,near) in aux.items():
            values[i] = (target ^ total(values[j] for j in near)) & mask
        return tuple(values[i] for i in range(len(rows)))

    return {i:g & live for i,g in groups.items()},allowed,decode


def can_drop(i, groups, allowed, stats):
    """Try to refute a solution of the other rows that blocks every option of i."""
    rest = [g for j,g in groups.items() if j != i]
    live = sum(rest)
    blockers = [live & ~allowed[a] for a in bitlist(groups[i])]
    if not all(blockers):
        stats['unconditional'] += 1
        return True
    # Fast proof if an entire remaining domain cannot coexist with blockers.
    if any(all(any(not (allowed[x] & b) for b in blockers) for x in bitlist(g))
           for g in rest):
        stats['one_row'] += 1
        return True
    # These groups require coverage only. A single choice may hit several.
    trial = {x:allowed[x] & live for x in bitlist(live)}
    stats['queries'] += 1
    if not filter_pairs(live,rest + blockers,trial)[0]:
        stats['joint'] += 1
        return True
    return False


def reduce_network(groups, allowed, stats, *, drop=True, audit=None, cycle_width=0):
    """Return a chosen mask, False for infeasible, None if undecided."""
    groups = dict(groups)
    live = sum(groups.values())
    if not all(groups.values()):
        return False
    if live:
        live,allowed = filter_pairs(live,list(groups.values()),
                                    {x:allowed[x] & live for x in bitlist(live)})
        if not live:
            return False
        groups = {i:g & live for i,g in groups.items()}
    fixed = [g for g in groups.values() if g.bit_count()==1]
    chosen = sum(fixed)
    groups = {i:g for i,g in groups.items() if g.bit_count()>1}
    stack = []
    while groups:
        if not drop:
            return None
        for i in sorted(groups, key=lambda j:-groups[j].bit_count()):
            if can_drop(i,groups,allowed,stats):
                if audit is not None:
                    audit((i,),groups,allowed)
                stack.append((groups.pop(i),))
                stats['dropped'] += 1
                break
        else:
            for path in cycles(groups,allowed,cycle_width):
                if certifies(path,groups,allowed,stats):
                    if audit is not None:
                        audit(path,groups,allowed)
                    stack.append(tuple(groups.pop(i) for i in path))
                    stats['cycles'] += 1
                    stats['cycle_rows'] += len(path)
                    break
            else:
                stats['remaining'] = len(groups)
                return None
    for block in reversed(stack):
        chosen = restore(block,chosen,allowed)
    return chosen


def discover(groups, target=0, *, drop=True, cycle_width=0, trials=0):
    original = tuple(tuple(r) for r in groups)
    if type(target) is not int or target<0 or any(type(x) is not int or x<0
                                                 for r in original for x in r):
        raise ValueError('expected unsigned bit masks')
    if not all(original):
        return Result('unsat',None,{})
    rows = tuple(tuple(sorted(set(r))) for r in original)
    stats = Counter()
    problem = compile_rows(rows,target,trials,stats)
    if problem is None:
        return Result('unknown',None,{'unsupported':1})
    if problem is False:
        return Result('unsat',None,dict(stats))
    network,allowed,decode = problem
    stats['auxiliary'] = len(rows)-len(network)
    result = reduce_network(network,allowed,stats,drop=drop,cycle_width=cycle_width)
    if result is None or result is False:
        return Result('unknown' if result is None else 'unsat',None,dict(stats))
    values = decode(result)
    if total(values)!=target:
        raise ArithmeticError('incorrect target')
    indices = tuple(r.index(x) for r,x in zip(original,values,strict=True))
    return Result('sat',indices,dict(stats))
