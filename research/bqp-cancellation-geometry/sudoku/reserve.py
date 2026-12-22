"""Learn which pools must lose their reserve and eliminate the resulting choices."""
from collections import defaultdict
from itertools import product
from math import prod

from . import attainment, divisor, invent_integer, tight


BUDGET = 4096


def layout(options,parents):
    """Use a disjoint resource assignment. Each literal belongs to one request."""
    terms = {x for row in options for x in row}
    if not options or not all(options) or len(terms)!=sum(map(len,options)):
        return
    use = {}
    for j,p in enumerate(parents):
        for x,w in p.weights.items():
            if x in terms:
                if x in use or w<=0:
                    return
                use[x] = j,w
    if len(use)!=len(terms):
        return
    return [sorted((use[x][0],use[x][1],x) for x in row) for row in options]


def split(rows,parents,cut):
    """Separate high-cost requests. Reserve the cheapest other use of each pool."""
    if type(cut)!=int or cut<=0:
        raise ValueError('invalid cost threshold')
    large = set()
    spare = {}
    for i,row in enumerate(rows):
        if all(w>=cut for j,w,x in row):
            large.add(i)
        else:
            for j,w,x in row:
                spare[j] = min(spare.get(j,w),w)
    return large,[p.space-spare.get(j,0) for j,p in enumerate(parents)]


def incidence(rows,indices):
    """For each pool use the cheapest eligible choice per request."""
    by_pool = defaultdict(dict)
    for i in indices:
        for j,w,x in rows[i]:
            by_pool[j][i] = min(by_pool[j].get(i,w),w)
    return by_pool


def seats(costs,space):
    left = space
    for i,c in enumerate(sorted(costs.values())):
        if c>left:
            return i
        left -= c
    return len(costs)


def cores(rows,large,budgets):
    """Find a deficient subset per connected component of the high-cost rows."""
    pools = incidence(rows,large)
    unseen = set(large)
    for i in sorted(large):
        if i not in unseen:
            continue
        pending = [i]
        unseen.remove(i)
        reached = set()
        for k in pending:
            for j,_,_ in rows[k]:
                if j not in reached:
                    reached.add(j)
                    more = unseen.intersection(pools[j])
                    pending.extend(sorted(more))
                    unseen -= more
        room = 0
        slots = {}
        for j in sorted(reached):
            count = seats(pools[j],budgets[j])
            slots[j] = range(room,room+count)
            room += count
        if room<len(pending):
            yield sorted(pending)
            continue
        adj = [{s for j,_,_ in rows[k] for s in slots[j]} for k in pending]
        core = tight.matching_core(adj,room)
        if core and len({s for k in core for s in adj[k]})<len(core):
            yield sorted(pending[k] for k in core)


def project(rows,parents,proof):
    """Recheck every shortage from its rows, independently of component search."""
    large,budgets = split(rows,parents,proof['reserve'])
    owner,domains = {},[]
    for ids in proof['cores']:
        if (not ids or any(type(i)!=int or i not in large for i in ids)
                or len(set(ids))!=len(ids)):
            raise ValueError('invalid shortage rows')
        pools = incidence(rows,ids)
        if any(j in owner for j in pools):
            raise ValueError('overlapping axes')
        if sum(seats(costs,budgets[j]) for j,costs in pools.items())>=len(ids):
            raise ValueError('no demonstrated shortage')
        owner.update(dict.fromkeys(pools,len(domains)))
        domains.append(tuple(sorted(pools)))
    if not domains:
        raise ValueError('no shortage')
    forbidden = set()
    for i,row in enumerate(rows):
        if i in large:
            continue
        required = {}
        for j,_,_ in row:
            if j not in owner or required.setdefault(owner[j],j)!=j:
                break
        else:
            forbidden.add(tuple(sorted(required.items())))
    return tuple(domains),forbidden


def eliminate(domains,forbidden,budget=BUDGET):
    """Exact variable elimination when the local tables fit. A miss is unknown."""
    live = set(range(len(domains)))
    factors = defaultdict(set)
    for pattern in forbidden:
        scope,values = zip(*pattern)
        factors[scope].add(values)
    stack = []
    peak = total = 0
    def report(status,answer=None):
        return dict(status=status,assignment=answer,peak=peak,entries=total,
                    axes=len(domains),patterns=len(forbidden))
    while live:
        near = {i:{i} for i in live}
        for scope in factors:
            for i in scope:
                near[i].update(scope)
        size,i = min((prod(len(domains[j]) for j in scope),i) for i,scope in near.items())
        if size>budget:
            return report('unknown')
        peak = max(peak,size)
        total += size
        live.remove(i)
        boundary = tuple(sorted(near[i]-{i}))
        incident = [(scope,factors.pop(scope)) for scope in list(factors) if i in scope]
        extension = {}
        for values in product(*(domains[j] for j in boundary)):
            table = dict(zip(boundary,values))
            for a in domains[i]:
                table[i] = a
                if all(tuple(table[j] for j in scope) not in bad for scope,bad in incident):
                    extension[values] = a
                    break
            else:
                factors[boundary].add(values)
        if not extension:
            return report('impossible')
        stack.append((i,boundary,extension))
    answer = [None]*len(domains)
    for i,boundary,extension in reversed(stack):
        answer[i] = extension[tuple(answer[j] for j in boundary)]
    if any(all(answer[i]==a for i,a in pattern) for pattern in forbidden):
        raise ArithmeticError('invalid projected witness')
    return report('possible',answer)


def modular(domains,forbidden):
    """Learn congruences on small local relations and certify a constant combination."""
    groups = defaultdict(set)
    for pattern in forbidden:
        scope,values = zip(*pattern)
        groups[scope].add(values)
    systems = defaultdict(list)
    for scope,bad in sorted(groups.items()):
        dims = tuple(len(domains[j]) for j in scope)
        if len(scope)>4 or prod(dims)>81:
            continue
        allowed = tuple(row for row in product(*(range(d) for d in dims))
                        if tuple(domains[j][x] for j,x in zip(scope,row)) not in bad)
        if not allowed:
            return dict(modulus=None,rows=1)
        keys,laws = invent_integer.invariants(dims,allowed)
        for m,coeff in laws:
            if m<2:
                continue
            # Recheck the inferred identity on every allowed local tuple.
            if any((coeff[0]+sum(c for (i,x),c in zip(keys,coeff[1:]) if row[i]==x))%m
                   for row in allowed):
                raise ArithmeticError('bad modular identity')
            # Global pool IDs are disjoint. Index zero is reserved for the constant.
            equation = {1+domains[scope[i]][x]:c for (i,x),c in zip(keys,coeff[1:])}
            equation[0] = coeff[0]
            systems[m].append(equation)
    for m,system in sorted(systems.items()):
        weights = divisor.refute(system,m,encode=dict)
        if weights:
            return dict(modulus=m,rows=len(system),combination=sorted(weights.items()))


def count_components(domains,forbidden):
    return attainment.shortage(domains,forbidden)


def analyze(domains,bad):
    result = eliminate(domains,bad)
    if result['status']=='unknown':
        counts = count_components(domains,bad)
        if counts:
            result.update(status='impossible',counts=counts)
            return result
        status,answer,traces = attainment.solve(domains,bad)
        if traces:
            result['attainment'] = traces
        if status!='unknown':
            result.update(status=status,assignment=answer)
            return result
        if answer:
            reduced = tuple((answer[i],) if i in answer else d for i,d in enumerate(domains))
            retry = eliminate(reduced,bad)
            if retry['status']!='unknown':
                retry['attainment'] = traces
                return retry
        cert = modular(domains,bad)
        if cert:
            result.update(status='impossible',arithmetic=cert)
    return result


def proposals(options,parents):
    rows = layout(options,parents)
    if rows is None:
        return
    cuts = sorted({min(w for _,w,_ in row) for row in rows})
    for cut in cuts[1:]:
        large,budgets = split(rows,parents,cut)
        groups = list(cores(rows,large,budgets))
        if groups:
            proof = dict(reserve=cut,cores=groups)
            domains,bad = project(rows,parents,proof)
            yield proof,analyze(domains,bad)


def discover(options,parents):
    for proof,result in proposals(options,parents):
        if result['status']=='impossible':
            return proof


def verify(options,parents,proof):
    rows = layout(options,parents)
    if rows is None:
        raise ValueError('missing or ambiguous option')
    domains,bad = project(rows,parents,proof)
    result = analyze(domains,bad)
    if result['status']!='impossible':
        raise ValueError('projected contradiction not certified')
    return result


def allocate(options,parents,proof,assignment):
    """Try to realize a projected solution in the resource system only."""
    rows = layout(options,parents)
    if rows is None:
        return
    domains,bad = project(rows,parents,proof)
    if (len(domains)!=len(assignment) or any(x not in d for x,d in zip(assignment,domains))
            or any(all(assignment[i]==x for i,x in pattern) for pattern in bad)):
        return
    large,_ = split(rows,parents,proof['reserve'])
    avoid = set(assignment)
    left = [p.space for p in parents]
    answer = [None]*len(options)
    for i in sorted(range(len(rows)),key=lambda i:i in large):
        for j,w,x in rows[i]:
            if (i in large or j not in avoid) and w<=left[j]:
                left[j] -= w
                answer[i] = x
                break
        else:
            return
    if any(sum(p.weights.get(x,0) for x in answer)>p.space for p in parents):
        raise ArithmeticError('invalid allocation')
    return answer


def construct(equations):
    """Attempt one active witness for a two-level system. Never a deduction."""
    from . import global_counts as gc
    from .arithmetic import Inconsistent,propagate
    equations = list(equations)
    reduced,mapping,rows = gc.prepare(equations)
    steps = gc.discover(rows)
    laws = gc.replay(rows,steps)
    for top in reversed(steps):
        if 'demands' not in top or not top['cap']:
            continue
        active = {a for _,a in top['demands']}
        if len(active)!=1 or any('demands' not in steps[j] for j in top['using']):
            continue
        options = [set(rows[i])-{-a} for i,a in top['demands']]
        parents = [laws[j] for j in top['using']]
        for proof,info in proposals(options,parents):
            if info['status']!='possible':
                continue
            chosen = allocate(options,parents,proof,info['assignment'])
            if chosen is None:
                continue
            pins = active|set(chosen)
            for j in top['using']:
                layer = steps[j]
                slots = {x:h for h in layer['using'] for x in steps[h].get('clique',())}
                used = set()
                for i,a in layer['demands']:
                    if a in chosen:
                        for x in rows[i]:
                            if x!=-a and x in slots and slots[x] not in used:
                                pins.add(x)
                                used.add(slots[x])
                                break
            fixed = {abs(x):int(x>0) for x in pins}
            if len(fixed)!=len(pins):
                continue
            try:
                propagate(rows,fixed)
                propagate(reduced,fixed)
            except Inconsistent:
                continue
            if not all(abs(y) in fixed for y in mapping.values()):
                continue
            values = {x:int(fixed[abs(y)]==(y>0)) for x,y in mapping.items()}
            if all(sum(values[abs(x)]==(x>0) for x in g)==1 for g in equations):
                return values
