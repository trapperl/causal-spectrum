"""Find maps between completions from binary compatibility tables alone."""
from collections import Counter
from itertools import combinations

from bqp_experiment_v5 import binary_kernel, bitlist
from .partners import filter_pairs
from .postpone import compile_rows, reduce_network
from .xor_solver import Result, total


def check_map(groups, allowed, mapping, seed=None):
    """Verify a map on every compatible pair, optionally inside a seed slice."""
    owner = {a:g for g in groups.values() for a in bitlist(g)}
    if seed is not None and seed not in owner:
        return False
    if any(a not in owner or b not in owner or owner[a]!=owner[b]
           for a,b in mapping.items()):
        return False
    active = sum(groups.values())
    if seed is not None:
        active &= allowed[seed]
        if mapping.get(seed,seed)==seed:
            return False
    for x,y in mapping.items():
        if x & active:
            for z in bitlist(allowed[x] & active):
                if not allowed[y] & mapping.get(z,z):
                    return False
    return True


def reflections(groups, allowed):
    """All minimal coupled swaps, with at most one transposition per row.

    The difference of the two compatibility rows must vanish or be a
    signed two-entry difference in every other domain, with matching
    reverse difference. Equal activation bits encode the latter case.
    """
    pairs = [(i,a,b) for i,g in groups.items() for a,b in combinations(bitlist(g),2)]
    coord = {a|b:1<<k for k,(_,a,b) in enumerate(pairs)}
    equations = set()
    for i,a,b in pairs:
        bit = coord[a|b]
        diff = allowed[a] ^ allowed[b]
        for j,g in groups.items():
            d = diff & g
            if i==j or not d:
                continue
            if d.bit_count()!=2 or (allowed[a] & d).bit_count()!=1:
                equations.add(bit)
                break
            u,v = bitlist(d)
            if (allowed[u]^allowed[v]) & groups[i] != a|b:
                equations.add(bit)
                break
            equations.add(bit ^ coord[d])
    for component in binary_kernel(sorted(equations),(1<<len(pairs))-1):
        rows = set()
        swap = {}
        for b in bitlist(component):
            i,x,y = pairs[b.bit_length()-1]
            if i in rows:
                break
            rows.add(i)
            swap[x],swap[y] = y,x
        else:
            if not check_map(groups,allowed,swap):
                raise ArithmeticError('invalid coupled reflection')
            yield swap


def repair(groups, allowed, a, b):
    """Force a -> b on its slice. Move only options that lose support.

    For each other live input x use one alternate in its own row, preferring
    values compatible with b. Binary domains have no ambiguity.
    """
    owner = {x:g for g in groups.values() for x in bitlist(g)}
    if a==b or owner[a]!=owner[b]:
        raise ValueError('expected distinct options from one domain')
    active = allowed[a] & sum(groups.values())
    mapping = {a:b}
    todo = [a]
    while todo:
        x = todo.pop()
        lost = allowed[x] & active & ~allowed[mapping[x]]
        for y in bitlist(lost):
            if y in mapping:
                continue
            choices = owner[y] & allowed[b] & ~y
            if not choices:
                return None
            mapping[y] = max(bitlist(choices),key=lambda z:(allowed[z] & active).bit_count())
            todo.append(y)
    if check_map(groups,allowed,mapping,a):
        return mapping
    return None


def step(groups, allowed, *, swaps=True, repairs=True):
    """Return a deletion and a replayable proof, or None when no test succeeds."""
    if swaps:
        for mapping in reflections(groups,allowed):
            x = min(mapping)
            return 'swap',mapping[x],mapping
    if repairs:
        for g in groups.values():
            for a in reversed(list(bitlist(g))):
                for b in bitlist(g ^ a):
                    mapping = repair(groups,allowed,a,b)
                    if mapping is not None:
                        return 'repair',a,mapping
    return None


def compress(groups, allowed, stats, *, swaps=True, repairs=True, audit=None):
    """Apply one certified deletion at a time, recomputing on each restriction."""
    groups = dict(groups)
    live = sum(groups.values())
    while groups:
        if not all(groups.values()):
            return None
        live,allowed = filter_pairs(live,list(groups.values()),
                                    {x:allowed[x] & live for x in bitlist(live)})
        if not live:
            return None
        groups = {i:g & live for i,g in groups.items()}
        proof = step(groups,allowed,swaps=swaps,repairs=repairs)
        if proof is None:
            break
        kind,a,mapping = proof
        if audit is not None:
            audit(groups,allowed,kind,a,mapping)
        stats[kind] += 1
        stats['largest_map'] = max(stats['largest_map'],len(mapping))
        live ^= a
        groups = {i:g & live for i,g in groups.items()}
    return groups,allowed


def transform(rows,target=0,*,swaps=True,repairs=True,audit=None):
    """No unrestricted search. Decode one witness in the original coordinates."""
    original = tuple(tuple(r) for r in rows)
    if type(target) is not int or target<0 or any(type(x) is not int or x<0
                                                 for r in original for x in r):
        raise ValueError('expected unsigned bit masks')
    if not all(original):
        return Result('unsat',None,{})
    problem = compile_rows(tuple(tuple(sorted(set(r))) for r in original),target)
    if problem is None:
        return Result('unknown',None,{'unsupported':1})
    if problem is False:
        return Result('unsat',None,{})
    groups,allowed,decode = problem
    stats = Counter()
    reduced = compress(groups,allowed,stats,swaps=swaps,repairs=repairs,audit=audit)
    if reduced is None:
        return Result('unsat',None,dict(stats))
    chosen = reduce_network(*reduced,stats,cycle_width=3)
    if chosen is None or chosen is False:
        return Result('unknown' if chosen is None else 'unsat',None,dict(stats))
    values = decode(chosen)
    if total(values)!=target:
        raise ArithmeticError('bad target after transformation')
    indices = tuple(r.index(x) for r,x in zip(original,values,strict=True))
    return Result('sat',indices,dict(stats))
