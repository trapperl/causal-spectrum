"""Read forbidden tuples from rows with one common switch and cross-row conflicts."""
from collections import defaultdict
from itertools import combinations

from . import reserve
from .arithmetic import Inconsistent,propagate


def links(rows,owners):
    graph = defaultdict(set)
    for row in rows:
        for x,y in combinations((v for v in row if v in owners),2):
            if owners[x]!=owners[y]:
                graph[x].add(y)
                graph[y].add(x)
    return graph


def suggest(rows,offers):
    """Look for rows of repeated choices and rows of single-use alternatives."""
    owners = {x:i for items in offers.values() for i,opts in items for x in opts}
    graph = links(rows,owners)
    for a,items in sorted(offers.items()):
        axes,tests = [],[]
        for i,opts in items:
            if any(len(graph[x])>=2 for x in opts):
                axes.append(i)
            elif all(len(graph[x])==1 for x in opts):
                tests.append(i)
        if axes and tests:
            yield dict(guard=a,axes=axes,tests=tests)


def project(rows,step):
    """Check a proposed orientation and recover every ban from exact-one rows."""
    if set(step)!={'guard','axes','tests'}:
        raise ValueError('bad guard record')
    a,axes,tests = step['guard'],step['axes'],step['tests']
    ids = axes+tests
    if (type(a)!=int or not a or not axes or not tests or
            any(type(i)!=int or not 0<=i<len(rows) for i in ids) or len(set(ids))!=len(ids)):
        raise ValueError('invalid guarded rows')
    opts = {}
    owners = {}
    for i in ids:
        row = rows[i]
        if -a not in row or len(row)<2 or len(set(map(abs,row)))!=len(row):
            raise ValueError('guard missing or ambiguous')
        opts[i] = tuple(x for x in row if x!=-a)
        for x in opts[i]:
            if x in owners:
                raise ValueError('repeated choice')
            owners[x] = i
    domains = tuple(opts[i] for i in axes)
    axis = {x:j for j,d in enumerate(domains) for x in d}
    graph = links(rows,owners)
    bans = set()
    escapes = []
    for i in tests:
        targets = {}
        for x in opts[i]:
            hits = graph[x].intersection(axis)
            if len(hits)!=1:
                raise ValueError('no unambiguous conflict')
            y, = hits
            targets[x] = y
        pattern = tuple(sorted({(axis[y],y) for y in targets.values()}))
        if len({j for j,y in pattern})!=len(pattern):
            raise ValueError('contradictory pattern')
        bans.add(pattern)
        escapes.append(targets)
    return domains,bans,escapes


def discover(rows,offers):
    for step in suggest(rows,offers):
        try:
            domains,bans,escapes = project(rows,step)
        except ValueError:
            continue
        yield step,reserve.analyze(domains,bans),escapes


def verify(rows,step):
    domains,bans,_ = project(rows,step)
    result = reserve.analyze(domains,bans)
    if result['status']!='impossible':
        raise ValueError('active case has not been refuted')
    return result


def construct(equations):
    """Try one active completion. No conclusions follow from a failed lift."""
    from . import global_counts as gc
    equations = list(equations)
    reduced,mapping,rows = gc.prepare(equations)
    for step,result,escapes in discover(rows,gc.offers(rows)):
        if result['status']!='possible':
            continue
        chosen = set(result['assignment'])
        pins = chosen|{step['guard']}
        for targets in escapes:
            pins.add(next(x for x,y in targets.items() if y not in chosen))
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
        if all(sum(values[abs(x)]==(x>0) for x in row)==1 for row in equations):
            return values
