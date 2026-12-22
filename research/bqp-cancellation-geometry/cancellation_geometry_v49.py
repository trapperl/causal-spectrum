"""R49. Joint bounds on signed correction groups in the archived 1613 residual."""
from collections import Counter
import json
import sys
from fractions import Fraction
from itertools import combinations
from random import Random

from bqp_experiment_v5 import reference
from cancellation_geometry_v9 import gap
from cancellation_geometry_v16 import chosen_directions
from cancellation_geometry_v21 import reduce_sector
from cancellation_geometry_v22 import hyperplane, restriction_pair
from cancellation_geometry_v34 import integer_gap
from cancellation_geometry_v48 import (archive, candidate_pairs, choose_pair, correction_terms,
                                      prepare_gap, quadratic_gap)


def enclosure(phase, live, width):
    return prepare_gap(phase,live,0,width)[:2]


def add(a,b):
    return a[0]+b[0],a[1]+b[1]


def intersect(a,b):
    result = max(a[0],b[0]),min(a[1],b[1])
    assert result[0] <= result[1]
    return result


def joint_phase(phases, live):
    """Sum over selector bits to sum two or four signed gaps in one table."""
    u = 1 << live.bit_length()
    f = set(phases[0])
    f ^= {t|u for t in phases[0]^phases[1]}
    live |= u
    if len(phases)==4:
        v = u << 1
        f ^= {t|v for t in phases[0]^phases[2]}
        f ^= {t|v|u for t in phases[0]^phases[1]^phases[2]^phases[3]}
        live |= v
    if any(t.bit_count()>3 for t in f):
        raise ValueError("expected a cubic joint representation")
    return frozenset(f),live


def column_bound(phases, live, singles, width):
    separate = (sum(a for a,_ in singles),sum(b for _,b in singles))
    if separate[0]==separate[1]:
        return separate
    pairs = {}
    for i,j in combinations(range(4),2):
        base = add(singles[i],singles[j])
        if base[0] != base[1]:
            f,w = joint_phase((phases[i],phases[j]),live)
            base = intersect(base,enclosure(f,w,width))
        pairs[i,j] = base
    best = separate
    for a,b,c,d in [(0,1,2,3),(0,2,1,3),(0,3,1,2)]:
        best = intersect(best,add(pairs[a,b],pairs[c,d]))
    f,w = joint_phase(phases,live)
    return intersect(best,enclosure(f,w,width))


def exact_for_diagnosis(f,v):
    lo,hi,plan = prepare_gap(f,v,20,0)
    if lo==hi:
        return lo
    if plan is None:
        raise ValueError("post hoc diagnostic exceeded width 20")
    _,phase,order,scale = plan
    return scale*integer_gap(phase,order)[0]


def refine_bounds(f,live,width,depth):
    """Frontiers through one fixed split tree. Each tuple records the interval
    and the number of nodes visited to reach that depth."""
    scale = 1
    while any(t.bit_count()==3 for t in f):
        previous = live
        f,live,mult,_ = reduce_sector(f,live)
        scale *= mult
        if not scale:
            return [((0,0),1)]*(depth+1)
        if live == previous:
            break
    bounds = enclosure(f,live,width)
    result = [(bounds,1)]
    if depth and bounds[0] != bounds[1]:
        pivot = chosen_directions(f,live,1)[0]
        children = [refine_bounds(h,w,width,depth-1) for h,w in hyperplane(f,live,pivot)]
        for (left,nl),(right,nr) in zip(*children):
            bounds = intersect(bounds,add(left,right))
            result.append((bounds,1+nl+nr))
    else:
        result *= depth+1
    return [(tuple(sorted((lo*scale,hi*scale))),count) for (lo,hi),count in result]


def study(cells,den,width,depth):
    center = sum(quadratic_gap({t for t in f if t.bit_count()<3},w) for f,w in cells)
    proxy = (1-Fraction(center,den))/2
    known = 0
    unknown = []
    by_depth = [(0,0)]*(depth+1)
    visits = [0]*(depth+1)
    open_terms = [0]*(depth+1)
    combined = (0,0)
    tightened = []
    for column,items in enumerate(zip(*(correction_terms(f,w) for f,w in cells),strict=True)):
        phases = [f for f,_ in items]
        live = items[0][1]
        assert all(w==live for _,w in items)
        # Cubic coefficients are identical on the four parallel cosets, so
        # the ordered monomial insertions line up across the four cells.
        singles = [enclosure(f,live,width) for f in phases]
        base = (sum(a for a,_ in singles),sum(b for _,b in singles))
        joint = column_bound(phases,live,singles,width)
        combined = add(combined,joint)
        if joint != base:
            tightened.append(column)
        for cell,(lo,hi) in enumerate(singles):
            if lo==hi:
                known += lo
                continue
            unknown.append((column,cell,phases[cell],live))
            frontiers = refine_bounds(phases[cell],live,width,depth)
            assert frontiers[0][0] == (lo,hi)
            for d,(bounds,count) in enumerate(frontiers):
                by_depth[d] = add(by_depth[d],bounds)
                visits[d] += count
                open_terms[d] += (bounds[0] != bounds[1])
    def prob(bounds):
        return tuple(sorted(proxy+Fraction(x,den) for x in bounds))
    return dict(proxy=proxy,fixed_part=proxy+Fraction(known,den),
                separate=prob(add(by_depth[0],(known,known))),joint=prob(combined),
                tightened_columns=tightened,remaining=len(unknown),
                refinement=[dict(depth=d,raw=prob(add(value,(known,known))),
                                 visits=visits[d],open=open_terms[d]) for d,value in enumerate(by_depth)]),unknown


def checks():
    rng = Random(4901)
    for n in range(5,9):
        v = (1<<n)-1
        for _ in range(10):
            f = frozenset(m for m in range(1<<n) if m.bit_count()<=3 and rng.randrange(4)==0)
            pair = rng.sample(range(1,1<<n),2)
            cells = list(restriction_pair(f,v,*pair))
            expected = (1-Fraction(gap(f,v),1<<n))/2
            report,_ = study(cells,1<<n,4,2)
            a,b = report['separate'],report['joint']
            assert a[0]<=b[0]<=expected<=b[1]<=a[1]
            for row in report['refinement']:
                lo,hi = row['raw']
                assert lo<=expected<=hi
            # Check the selector identity itself against independent truth tables.
            for items in zip(*(correction_terms(h,w) for h,w in cells),strict=True):
                phases = [h for h,_ in items]
                w = items[0][1]
                for group in (phases[:2],phases):
                    joined,active = joint_phase(group,w)
                    assert gap(joined,active) == sum(gap(h,w) for h in group)
    print("40 exhaustive small-phase controls passed",file=sys.stderr,flush=True)


def run():
    for seed,f,v,den,gates,output in archive():
        if seed != 1613:
            continue
        pair = choose_pair(f,v,candidate_pairs(f,v))
        cells = list(restriction_pair(f,v,*pair))
        report,unknown = study(cells,den,8,6)
        # Post hoc only. The solver does not use these values to form bounds.
        values = [(i,c,Fraction(exact_for_diagnosis(h,w),den)) for i,c,h,w in unknown]
        p = reference(gates,output)[0]
        signed = sum(x for _,_,x in values)
        mass = sum(abs(x) for _,_,x in values)
        assert report['fixed_part']+signed == p
        for lo,hi in [report['joint'],report['separate']]+[r['raw'] for r in report['refinement']]:
            assert lo <= p <= hi
        counts = Counter(i for i,_,_ in values)
        report.update(seed=seed,width=8,parities=pair,reference=p,unresolved_values=values,
                      signed=signed,absolute_mass=mass,columns_with_unresolved=len(counts),
                      shared_columns=sum(count>1 for count in counts.values()))
        print(json.dumps(report,default=str),flush=True)
        return


if __name__ == '__main__':
    checks()
    run()
