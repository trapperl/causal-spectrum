"""Conditional maps on Sudoku events. No enumeration and no solution oracle."""
from collections import Counter
import json
import sys

from .alphabets import valid
from .invent_boards import tables,read
from .map_search import step,verify
from .partners import filter_pairs
from .sudoku import bitlist


def close(mask,units,allowed):
    return filter_pairs(mask,units,{x:allowed[x]&mask for x in bitlist(mask)})


def split(live,units,allowed,cells):
    """Temporarily omit fixed events and their already covered groups."""
    fixed = sum(x for x in bitlist(live) if allowed[x]&live==live)
    rest = live & ~fixed
    pending = sorted({g&rest for g in units if g&rest},key=lambda g:(g.bit_count(),g))
    rel = {x:allowed[x]&rest for x in bitlist(rest)}
    owner = {x:g&rest for g in cells for x in bitlist(g&rest)}
    return rest,pending,rel,owner


def images(source,compatible,target,outputs,owner):
    """Arc consistency on images. Try just one continuation at each tie."""
    menus = {x:owner[x]&target for x in bitlist(source)}
    def propagate(todo):
        while todo:
            x = todo.pop()
            support = 0
            for value in bitlist(menus[x]):
                support |= outputs[value]
            for y in bitlist(compatible[x]&source):
                if menus[y]&~support:
                    menus[y] &= support
                    if not menus[y]:
                        return False
                    todo.add(y)
        return True

    if not all(menus.values()) or not propagate(set(menus)):
        return None
    while True:
        ties = [x for x,d in menus.items() if d.bit_count()>1]
        if not ties:
            return menus
        x = min(ties,key=lambda x:(bool(menus[x]&x),menus[x].bit_count(),x))
        menus[x] = (menus[x]&x) or max(bitlist(menus[x]),
                                       key=lambda v:(outputs[v]&target).bit_count())
        if not propagate({x}):
            return None


def check(source,compatible,rel,owner,a,b,f):
    """Verify all permitted input pairs against the unrestricted current relation."""
    if (not source&a or a==b or f.get(a)!=b or set(f)!=set(bitlist(source))
            or any(y not in owner or owner[x]!=owner[y] for x,y in f.items())):
        return False
    return all(rel[f[x]]&f[y] for x in f for y in bitlist(compatible[x]&source))


def find(rest,pending,rel,owner):
    cache = {}
    def branch(a):
        if a not in cache:
            cache[a] = close(rel[a],pending,rel)
        return cache[a]
    for a in bitlist(rest):
        source,compatible = branch(a)
        if not source:
            return a,0,{}
        for b in bitlist(owner[a]^a):
            target,outputs = branch(b)
            if not target:
                continue
            f = images(source,compatible,target,outputs,owner)
            # Exclude a syntactically constant output per cell. Actual variation
            # on real completions is measured separately in the audit.
            if f and len(set(f.values()))>len(set(owner.values())):
                if not check(source,compatible,rel,owner,a,b,f):
                    raise ArithmeticError('unverified conditional map')
                return a,b,f
    return None


def binary(live,cells,allowed):
    """Every pairwise compatible partial choice extends when domains are binary."""
    chosen = 0
    for g in cells:
        options = g&live
        for x in bitlist(chosen):
            options &= allowed[x]
        if not options:
            raise ArithmeticError('missing binary support')
        chosen |= options & -options
    return chosen


def initial(grid):
    n,ids,data = tables(grid)
    # One event per placement. Match the earlier tuple order within cells.
    # Merging logically equal events across cells would spoil the partition.
    order = [j for scope,_ in data[:n*n] for j in reversed(scope)]
    names = {j:1<<i for i,j in enumerate(order)}
    live = (1<<len(order))-1
    units = [sum(names[j] for j in scope) for scope,_ in data]
    cells = units[:n*n]
    al = {x:live for x in names.values()}
    for g in units:
        for x in bitlist(g):
            al[x] &= ~(g^x)
    def board(mask):
        x = tuple(int(bool(mask&names[j])) for j in range(len(order)))
        if not valid([2]*len(ids),data,x):
            raise ArithmeticError('invalid placement cover')
        return read(n,sum(b for b,i in ids.items() if x[i]))
    return live,units,al,cells,board


def prefix(live,units,al):
    """Replay the frozen global pass until it stalls or determines the result."""
    stats = Counter()
    while live:
        live,al = close(live,units,al)
        if not live or all((g&live).bit_count()==1 for g in units):
            break
        batch = step(live,units,al,stats)
        if not batch:
            break
        target = batch[0][1]
        removed = sum(a for a,b,f in batch)
        if (removed.bit_count()!=len(batch) or target&removed or
                not any(g&target and g&removed==removed for g in units) or
                not all(b==target and verify(live,units,al,f,a,b) for a,b,f in batch)):
            raise ArithmeticError('invalid global batch')
        live &= ~removed
        stats['maps'] += len(batch)
    return live,al,stats['maps']


def finish_one(live,units,al,cells):
    """Look for one feasible binary restriction. Never infer failure from a miss."""
    for x in bitlist(live):
        if al[x]&live==live:
            continue
        small,rel = close(live&al[x],units,al)
        if small and all((g&small).bit_count()<=2 for g in cells):
            return x,binary(small,cells,rel)
    return None


def solve(grid,*,finish=True,parity=False,balance=False,moments=False,census=False,tight=False,borrow=False,phases=False,focus=False,joint=False):
    live,units,al,cells,board = initial(grid)
    if parity:
        from .rigid_strip import reduce_events
        live,al,stats = reduce_events(live,units,al)
    if balance or moments or census or borrow or phases or focus or joint:
        from .balance import reduce_events as count_events
    if balance:
        live,al,bounds = count_events(live,units,al)
    if moments:
        from .moments import deductions as moment_moves
        live,al,counts = count_events(live,units,al,deduce=moment_moves)
    if census:
        from .census import deductions as census_moves
        live,al,counts_by_column = count_events(live,units,al,deduce=census_moves)
    if tight:
        from .tight import reduce_events as tighten
        live,al,capacity = tighten(live,units,al,cells)
    if joint:
        from .joint import deductions as joint_moves
        live,al,joint_stats = count_events(live,units,al,deduce=joint_moves)
    elif focus:
        from .focus import deductions as subset_moves
        live,al,focused = count_events(live,units,al,deduce=subset_moves)
    elif phases:
        from .phases import deductions as phase_moves
        live,al,phased = count_events(live,units,al,deduce=phase_moves)
    elif borrow:
        from .borrow import deductions as borrowed_moves
        live,al,borrowed = count_events(live,units,al,deduce=borrowed_moves)
    live,al,count = prefix(live,units,al)
    trace = []
    result = dict(status='unknown',global_maps=count,steps=trace)
    if parity:
        result['parity'] = stats
    if balance:
        result['balance'] = bounds
    if moments:
        result['moments'] = counts
    if census:
        result['census'] = counts_by_column
    if tight:
        result['tight'] = capacity
    if joint:
        result['joint'] = joint_stats
    elif focus:
        result['focus'] = focused
    elif phases:
        result['phases'] = phased
    elif borrow:
        result['borrow'] = borrowed
    while live:
        if all((g&live).bit_count()<=2 for g in cells):
            chosen = binary(live,cells,al)
            result.update(status='sat',grid=board(chosen))
            return result
        proof = find(*split(live,units,al,cells))
        if not proof:
            terminal = finish_one(live,units,al,cells) if finish else None
            if terminal:
                seed,chosen = terminal
                result.update(status='sat',grid=board(chosen),terminal_seed=seed.bit_length())
            return result
        a,b,f = proof
        # Event labels are one-based bit positions in the frozen tuple compiler.
        trace.append([a.bit_length(),b.bit_length(),
                      [[x.bit_length(),v.bit_length()] for x,v in f.items() if x!=v]])
        live,al = close(live^a,units,al)
    result['status'] = 'unsat'
    return result


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--parity',action='store_true')
    parser.add_argument('--balance',action='store_true')
    parser.add_argument('--moments',action='store_true')
    parser.add_argument('--census',action='store_true')
    parser.add_argument('--tight',action='store_true')
    parser.add_argument('--borrow',action='store_true')
    parser.add_argument('--phases',action='store_true',help='include coordinated maps and square tests, implies --borrow')
    parser.add_argument('--focus',action='store_true',help='discover subsets and combine local templates, includes phase rules')
    parser.add_argument('--joint',action='store_true',help='discover label groups from nonlinear products, includes focus rules')
    options = parser.parse_args()
    print(json.dumps(solve(json.load(sys.stdin),parity=options.parity,balance=options.balance,
                           moments=options.moments,census=options.census,tight=options.tight,
                           borrow=options.borrow,phases=options.phases,focus=options.focus,joint=options.joint)))
