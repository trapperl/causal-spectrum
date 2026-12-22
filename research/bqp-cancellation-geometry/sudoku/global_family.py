"""Exact-one families for testing the discovery of nested resource counts."""
from itertools import combinations, product
from . import capacity,unique_family


def system(slots,costs,*,pools=3,depth=1,eligible=None,compact=False):
    """A job chooses a pool and requests its full cost in that pool."""
    if pools<3 or slots<3 or depth<1 or len(costs)<2 or min(costs)<2:
        raise ValueError('need repeated choices and at least three alternatives')
    rows = []
    values = [True]
    def bit(value=False):
        values.append(value)
        return len(values)-1
    def branch(switches,level):
        if level:
            children = [[] for _ in range(pools)]
        demands = []
        for active,cost in switches:
            off = bit(True)
            rows.append((active,off))
            for _ in range(cost):
                options = tuple(bit() for _ in range(pools if level else slots))
                rows.append((off,)+options)
                if level:
                    for group,x in zip(children,options):
                        group.append((x,2))
                else:
                    demands.append(options)
        if level:
            for group in children:
                branch(group,level-1)
        else:
            for slot in zip(*demands):
                if compact:
                    rows.append((*slot,bit(True)))
                    continue
                for x,y in combinations(slot,2):
                    rows.append((x,y,bit(True)))
    # The first choice selects a pool, with a possibly different cost per job.
    children = [[] for _ in range(pools)]
    if eligible is None:
        eligible = [range(pools)]*len(costs)
    for cost,ids in zip(costs,eligible,strict=True):
        choices = tuple(bit() for _ in ids)
        rows.append((0,)+choices)
        for j,x in zip(ids,choices):
            children[j].append((x,cost))
    for group in children:
        branch(group,depth-1)
    return rows,values


def puzzle(*args,split=True,**kwargs):
    data = system(*args,**kwargs)
    if split:
        data = capacity.ternary(*data)
    return unique_family.Board(unique_family.compile_graph(*data))


def obstruction(double=False,*,compact=False):
    """One or four large items per block, one small item per transversal."""
    blocks = [tuple(range(3*i,3*i+3)) for i in range(3)]
    large = blocks*(4 if double else 1)
    costs = [9 if double else 18]*len(large)+[2]*27
    return system(18,costs,pools=9,eligible=large+list(product(*blocks)),compact=compact)
