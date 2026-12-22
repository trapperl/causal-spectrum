"""Determine which selections can attain a tight counting bound."""
from collections import Counter, defaultdict
from itertools import combinations
from math import comb
from typing import NamedTuple

from . import divisor,partners,tight
from .sudoku import bitlist


class Group(NamedTuple):
    values: tuple
    bans: set
    cap: int


def layers(domains,forbidden):
    """Recover groups of values, their seat bounds and a tight or deficient set."""
    by_size = defaultdict(set)
    for pattern in forbidden:
        by_size[len(pattern)].add(tuple(sorted(pattern)))
    for t,bans in sorted(by_size.items()):
        graph = {(i,x):set() for i,domain in enumerate(domains) for x in domain}
        anchored = defaultdict(set)
        for pattern in bans:
            root = pattern[0]
            anchored[root].add(pattern)
            for v in pattern:
                graph[root].add(v)
                graph[v].add(root)
        slots = [set() for _ in domains]
        groups = []
        room = 0
        while graph:
            queue = [next(iter(graph))]
            seen = set(queue)
            local = set()
            for v in queue:
                local.update(anchored[v])
                for w in graph.pop(v):
                    if w not in seen:
                        seen.add(w)
                        queue.append(w)
            axes = {i for i,x in queue}
            cap = len(axes)
            missing = comb(len(queue),t)-len(local)
            while comb(cap,t)>missing:
                cap -= 1
            groups.append(Group(tuple(sorted(queue)),local,cap))
            for i in axes:
                slots[i].update(range(room,room+cap))
            room += cap
        core = tight.matching_core(slots,room)
        if core:
            seats = {s for i in core for s in slots[i]}
            yield t,groups,core,len(seats)


def shortage(domains,forbidden):
    for t,groups,core,seats in layers(domains,forbidden):
        if seats<len(core):
            return dict(arity=t,capacities=sorted(g.cap for g in groups),shortage=sorted(core))


def states(group,core,t):
    """All full selections inside a tight set, or None if the bound is truncated."""
    values,bans,c = group
    if not c:
        return [()]
    v = len(values)
    missing = comb(v,t)-len(bans)
    if c<v and comb(c+1,t)<=missing:
        # Only the number of distinct axes bounds this group. No size guarantee.
        return None
    freq = Counter(x for ban in bans for x in ban)
    required,optional = [],[]
    for x in values:
        degree = comb(v-1,t-1)-freq[x]
        can_take = x[0] in core and degree>=comb(c-1,t-1)
        if missing-degree<comb(c,t):
            if not can_take:
                return []
            required.append(x)
        elif can_take:
            optional.append(x)
    if len(required)>c:
        return []
    out = []
    for rest in combinations(optional,c-len(required)):
        chosen = set(required).union(rest)
        if len({i for i,x in chosen})!=c:
            continue
        ordered = tuple(sorted(chosen))
        if comb(c,t)<=len(bans):
            blocked = any(part in bans for part in combinations(ordered,t))
        else:
            blocked = any(chosen.issuperset(ban) for ban in bans)
        if not blocked:
            out.append(ordered)
    return out


def compatible(tables,core,trace):
    """Represent a whole local filling by a single exact-one alternative."""
    entries = []
    units = []
    axes = dict.fromkeys(sorted(core),0)
    for table in tables:
        if not table:
            return 'impossible',None
        units.append(((1<<len(table))-1)<<len(entries))
        for state in table:
            for i,x in state:
                axes[i] |= 1<<len(entries)
            entries.append(state)
    units.extend(axes.values())
    live = (1<<len(entries))-1
    allowed = {x:live for x in bitlist(live)}
    for g in units:
        for x in bitlist(g):
            allowed[x] &= ~g|x
    live,allowed = partners.filter_pairs(live,units,allowed)
    trace['surviving'] = live.bit_count()
    if not live:
        return 'impossible',None
    forced = []
    for g in units[:len(tables)]:
        options = [set(entries[x.bit_length()-1]) for x in bitlist(g&live)]
        forced.extend(set.intersection(*options))
    trace['forced'] = [list(v) for v in sorted(forced)]
    if any((g&live).bit_count()>2 for g in units[:len(tables)]):
        eqs = [[x.bit_length() for x in bitlist(g&live)] for g in units]
        # As in tight.consequences, also try the number of required rows.
        for modulus in dict.fromkeys((2,3,len(tables))):
            if modulus<2:
                continue
            proof = divisor.refute(eqs,modulus)
            if proof:
                trace['modulus'] = modulus
                trace['combination'] = [list(pair) for pair in sorted(proof.items())]
                return 'impossible',None
    if all(len(table)==3 for table in tables) and live.bit_count()==len(entries):
        from .substitutions import from_tables
        status,answer,record = from_tables(tables,core)
        if status!='unknown':
            trace['substitutions'] = record
            return status,answer
    # A greedy failure after pinning is never an unconditional contradiction.
    while True:
        choices = [g&live for g in units[:len(tables)] if (g&live).bit_count()>1]
        if not choices:
            answer = dict(v for x in bitlist(live) for v in entries[x.bit_length()-1])
            if answer.keys()!=core or any((g&live).bit_count()!=1 for g in units):
                raise ArithmeticError('invalid covering')
            return 'possible',answer
        row = min(choices,key=int.bit_count)
        live &= allowed[row&-row]
        allowed = {x:y&live for x,y in allowed.items() if x&live}
        live,allowed = partners.filter_pairs(live,units,allowed)
        if not live:
            return 'unknown',None


def solve(domains,forbidden):
    """Certify an obstruction, check a full assignment or retain forced choices."""
    pins = {}
    traces = []
    for t,groups,core,seats in layers(domains,forbidden):
        trace = dict(arity=t,axes=sorted(core),seats=seats)
        if seats<len(core):
            return 'impossible',None,[trace]
        active = [g for g in groups if any(i in core for i,x in g.values)]
        tables = [states(g,core,t) for g in active]
        if any(table is None for table in tables):
            continue
        trace['sizes'] = list(map(len,tables))
        traces.append(trace)
        status,answer = compatible(tables,core,trace)
        if status=='impossible':
            return status,None,traces
        for i,x in trace['forced']:
            if pins.setdefault(i,x)!=x:
                return 'impossible',None,traces
        if answer and len(answer)==len(domains) and all(
                any(answer[i]!=x for i,x in pattern) for pattern in forbidden):
            return 'possible',[answer[i] for i in range(len(domains))],traces
    return 'unknown',pins,traces
