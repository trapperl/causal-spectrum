"""Prove extension for entire induced cycles by sharing endpoint relations."""
from collections import deque
from itertools import combinations
from .sudoku import bitlist


def cycles(groups, allowed, width):
    """One shortest chordless cycle per eligible wedge, suppress duplicates."""
    graph = {i:set() for i,g in groups.items() if g.bit_count()<=width}
    for i,j in combinations(graph,2):
        if any(groups[j] & ~allowed[x] for x in bitlist(groups[i])):
            graph[i].add(j)
            graph[j].add(i)
    seen = set()
    for i in graph:
        for a,b in combinations(sorted(graph[i]),2):
            parent = {a:None}
            todo = deque([a])
            while todo and b not in parent:
                v = todo.popleft()
                for w in sorted(graph[v]):
                    if w in parent or w==i or (w in graph[i] and w!=b):
                        continue
                    parent[w] = v
                    todo.append(w)
            if b in parent:
                path = [i,b]
                while path[-1]!=a:
                    path.append(parent[path[-1]])
                key = frozenset(path)
                if key not in seen:
                    seen.add(key)
                    yield tuple(path)


def possible_domains(domain, outside, allowed):
    states = {domain}
    for other in outside:
        restrictions = {domain & allowed[x] for x in bitlist(other)}
        if restrictions!={domain}:
            states = {d & mask for d in states for mask in restrictions}
            if 0 in states:
                break
    return states


def advance(endpoints, domain, allowed):
    out = 0
    for x in bitlist(endpoints):
        out |= allowed[x]
    return domain & out


def certifies(path, groups, allowed, stats, cap=2048):
    """Prove that all combinations of outside restrictions admit an extension."""
    outside = [g for i,g in groups.items() if i not in path]
    start = list(bitlist(groups[path[0]]))
    states = None
    for i in path:
        domains = possible_domains(groups[i],outside,allowed)
        if 0 in domains:
            return False
        if states is None:
            states = {tuple(a & d for a in start) for d in domains}
        else:
            new = set()
            for state in states:
                for d in domains:
                    nxt = tuple(advance(row,d,allowed) for row in state)
                    if not any(nxt):
                        return False
                    new.add(nxt)
                    if len(new)>cap:
                        stats['state_cap'] += 1
                        return False
            states = new
        stats['peak'] = max(stats['peak'],len(states))
    return all(any(row & allowed[a] for a,row in zip(start,state)) for state in states)


def restore(block, chosen, allowed):
    """Path DP on the actual outside assignment. Carry one witness per endpoint."""
    for start in bitlist(block[0]):
        if chosen & ~allowed[start]:
            continue
        paths = {start:start}
        for domain in block[1:]:
            nxt = {}
            for a,history in paths.items():
                for b in bitlist(domain & allowed[a]):
                    if not chosen & ~allowed[b]:
                        nxt[b] = history | b
            paths = nxt
        for end,history in paths.items():
            if end & allowed[start]:
                return chosen | history
    raise ArithmeticError('invalid extension')
