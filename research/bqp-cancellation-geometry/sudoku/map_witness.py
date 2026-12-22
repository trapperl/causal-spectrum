"""Construct one witness after deduction stalls. Never infer failure from a guess."""
from collections import Counter
from .alphabets import normalize,events,valid
from .map_search import step,graph,refine,classes
from .partners import filter_pairs
from .sudoku import bitlist


def construct(sizes,tables,*,maps=False,bundles=False,audit=None):
    """Use one deterministic path, with no retry after a committed choice."""
    sizes,data = normalize(sizes,tables)
    live,units,allowed,decode,_,_ = events(sizes,data)
    stats = Counter()
    def result(status,x=None):
        return status,x,dict(stats)
    while True:
        if not all(g & live for g in units):
            return result('unknown' if stats['choices'] else 'unsat')
        live,allowed = filter_pairs(live,units,{x:allowed[x] & live for x in bitlist(live)})
        if not live and units:
            return result('unknown' if stats['choices'] else 'unsat')
        group = min((g & live for g in units if (g & live).bit_count()>1),
                    key=lambda g:(g.bit_count(),g),default=None)
        if group is None:
            x = decode(live)
            if not valid(sizes,data,x):
                raise ArithmeticError('bad completion')
            return result('sat',x)
        if maps and not stats['choices']:
            certs = step(live,units,allowed,stats)
            if certs:
                stats['maps'] += len(certs)
                live &= ~sum(a for a,b,f in certs)
                continue
        if audit and not stats['choices']:
            audit(live,units,allowed,decode)
        if bundles:
            edges,colors = graph(live,units,allowed)
            base,_ = refine(edges,edges,colors,colors)
            options = [sum(xs) for xs in classes(base).values()
                       if allowed[xs[0]] & live!=live]
            options.sort(key=lambda s:(-s.bit_count(),-allowed[s & -s].bit_count(),s))
        else:
            options = [group & -group]
        for bag in options:
            mask = live
            for x in bitlist(bag):
                mask &= allowed[x]
            if mask & bag!=bag or mask==live:
                continue
            if bundles:
                stats['bundle_tests'] += 1
                mask,_ = filter_pairs(mask,units,{x:allowed[x] & mask for x in bitlist(mask)})
                if not mask:
                    continue
            stats['choices'] += 1
            live = mask
            break
        else:
            return result('unknown')
