"""R48. Certified signed corrections to a two-parity quadratic approximation."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
from random import Random
import json
import sys

import numpy as np

from bqp_experiment_v5 import BudgetExceeded, bitlist, random_circuit, reference
from bqp_modular_experiment import elimination_order
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import search
from cancellation_geometry_v16 import checkpoint, chosen_directions, correlation_bound, quadratic_gap
from cancellation_geometry_v17 import compact
from cancellation_geometry_v21 import reduce_sector
from cancellation_geometry_v22 import multi_proposals, restriction_pair
from cancellation_geometry_v28_cases import RECIPES
from cancellation_geometry_v34 import integer_gap


def archive():
    """Reconstruct the R28 residual and its *signed* circuit normalization."""
    for n,depth,seed,extended in RECIPES:
        gates = [('H',i) for i in range(n)] + random_circuit(n,depth,Random(seed))
        if extended:
            gates += [('H',n),('H',n+1),('CCX',n,n+1,n+2),('CCX',0,n+2,n+3)]
            output = n+3
        else:
            gates.append(('CCX',3,n-2,n))
            output = n
        f,v,den = checkpoint(gates,output)
        order = list(bitlist(v))
        root,_ = ordered_tree(f,order)
        f,v,exponent,*_ = search(f,v,order,steps=2,initial=root)
        residual,active,factor,_ = reduce_sector(f,v)
        assert factor and active
        yield (seed,compact(residual,active), (1<<active.bit_count())-1,
               den/(Fraction(2)**exponent*factor),gates,output)


def candidate_pairs(f,v):
    cubic = frozenset(t for t in f if t.bit_count()==3)
    axis = chosen_directions(cubic,v,8)
    proposed,_ = multi_proposals(cubic,v.bit_count(),top=8)
    candidates = sorted(set(axis+proposed))
    return tuple(combinations(candidates,2))


def choose_pair(f,v,pairs):
    """Minimize the number of cubic defects. Use no reference or gap values."""
    cubic = frozenset(t for t in f if t.bit_count()==3)
    def score(pair):
        restricted,_ = next(restriction_pair(cubic,v,*pair))
        return (sum(t.bit_count()==3 for t in restricted),
                sum(t.bit_count() for t in pair),pair)
    return min(pairs,key=score)


def bounded_table_gap(f,v,cap):
    """Keep signs until a bucket must split. After that point bound |gap|
    by summing one nonnegative group and maximizing the remaining groups."""
    if cap < max((t.bit_count() for t in f),default=0):
        raise ValueError("table cap smaller than an input factor")
    factors = []
    scalar = -1 if 0 in f else 1
    for m in sorted(f-{0}):
        scope = tuple(bitlist(m))
        table = np.ones((2,)*len(scope),dtype=object)
        table.flat[-1] = -1
        factors.append((m,table))
    signed = True
    while v:
        neighborhoods = {b:b for b in bitlist(v)}
        for m,_ in factors:
            for b in bitlist(m):
                neighborhoods[b] |= m
        x = min(neighborhoods,key=lambda b:(neighborhoods[b].bit_count(),b))
        v ^= x
        if signed and neighborhoods[x].bit_count()>cap:
            factors = [(m,np.abs(a)) for m,a in factors]
            scalar = abs(scalar)
            signed = False
        touching = sorted(((m,a) for m,a in factors if m&x),key=lambda z:-z[0].bit_count())
        factors = [(m,a) for m,a in factors if not m&x]
        if not touching:
            scalar *= 2
            continue
        groups = []
        for m,a in touching:
            for i,(scope,tables) in enumerate(groups):
                if (scope|m).bit_count()<=cap:
                    tables.append((m,a))
                    groups[i] = scope|m,tables
                    break
            else:
                groups.append((m,[(m,a)]))
        for i,(scope,tables) in enumerate(groups):
            axes = list(bitlist(scope))
            prod = 1
            for m,a in tables:
                prod = prod * a.reshape(tuple(2 if m&b else 1 for b in axes))
            axis = axes.index(x)
            out = prod.sum(axis=axis) if i==0 else prod.max(axis=axis)
            if scope == x:
                scalar *= int(out)
            else:
                factors.append((scope^x,out))
        if not scalar:
            return 0,0
    assert not factors
    return (scalar,scalar) if signed else (-scalar,scalar)


def prepare_gap(f,v,cap,relax):
    """Return a rigorous gap interval and, if affordable, a plan to refine it."""
    scale = 1
    while any(t.bit_count()==3 for t in f):
        before = v
        f,v,mult,_ = reduce_sector(f,v)
        scale *= mult
        if not scale:
            return 0,0,None
        if before == v:
            break
    if not any(t.bit_count()==3 for t in f):
        z = scale*quadratic_gap(f,v)
        return z,z,None
    bound = abs(scale)*correlation_bound(f,v,chosen_directions(f,v,min(2,v.bit_count())))
    if relax and bound:
        lo,hi = bounded_table_gap(f,v,relax)
        if lo == hi:
            return lo*scale,hi*scale,None
        bound = min(bound,abs(scale)*hi)
    if not bound or not cap:
        return -bound,bound,None
    try:
        order,width = elimination_order(f,v,max_width=cap)
    except BudgetExceeded:
        return -bound,bound,None
    return -bound,bound,(width,f,order,scale)


def correction_terms(f,v):
    """Add cubic monomials in deterministic order; each toggle affects one
    affine subcube. The resulting sum of signed corrections is exact."""
    q = frozenset(t for t in f if t.bit_count()<3)
    defects = sorted(f-q)
    prefix = q
    for term in defects:
        # Condition all three bits to 1; duplicate ANF terms cancel.
        restricted = set()
        for m in prefix:
            key = m & ~term
            restricted.symmetric_difference_update((key,))
        yield frozenset(restricted), v ^ term
        prefix = prefix | {term}


def audit(f,v,pair,cap,relax=0):
    cells = list(restriction_pair(f,v,*pair)) if pair else [(f,v)]
    center = err_lo = err_hi = initially_unresolved = 0
    plans = []
    defects = 0
    for phase,live in cells:
        center += quadratic_gap({t for t in phase if t.bit_count()<3},live)
        for subproblem,free in correction_terms(phase,live):
            defects += 1
            lo,hi,plan = prepare_gap(subproblem,free,cap,relax)
            err_lo -= 2*hi
            err_hi -= 2*lo
            initially_unresolved += (lo != hi)
            if plan is not None:
                plans.append((plan,lo,hi))
    yield center,err_lo,err_hi,0,0,initially_unresolved,defects,0
    # Prefer smaller tables, then the widest unresolved interval.
    plans.sort(key=lambda t: (t[0][0],t[1]-t[2]))
    entries = 0
    for count,((width,phase,order,scale),lo,hi) in enumerate(plans,1):
        result,stats = integer_gap(phase,order)
        exact = scale*result
        assert lo <= exact <= hi
        err_lo += 2*(hi-exact)
        err_hi += 2*(lo-exact)
        entries += stats['product_entries']
        yield center,err_lo,err_hi,width,count,initially_unresolved-count,defects,entries


def probability_interval(center,lo,hi,den):
    a,b = sorted(( (1-Fraction(center+x,den))/2 for x in (lo,hi) ))
    return max(0,a),min(1,b)


def checks():
    from cancellation_geometry_v9 import gap
    rng = Random(4801)
    for n in range(3,8):
        live=(1<<n)-1
        for _ in range(12):
            f=frozenset(t for t in range(1<<n) if t.bit_count()<=3 and rng.randrange(4)==0)
            pair=tuple(rng.sample(range(1,1<<n),2))
            exact=gap(f,live)
            tl,th = bounded_table_gap(f,live,3)
            assert tl <= exact <= th
            for cap in (0,4):
                for q,a,b,*_ in audit(f,live,pair,cap):
                    assert q+a <= exact <= q+b
                for q,a,b,*_ in audit(f,live,pair,cap,relax=3):
                    assert q+a <= exact <= q+b
        print("truth-table checks passed at",n,file=sys.stderr,flush=True)


def run():
    for seed,f,v,den,gates,output in archive():
        pairs = candidate_pairs(f,v)
        pair = choose_pair(f,v,pairs)
        rows = []
        report = dict(seed=seed,bits=v.bit_count(),denominator=den,parity_masks=pair)
        for picked in ((),pair):
            comparison = {}
            report["pair" if picked else "no_pair"] = comparison
            first = None
            for row in audit(f,v,picked,17):
                q,a,b,width,count,left,defects,entries = row
                lo,hi = probability_interval(q,a,b,den)
                rows.append((lo,hi))
                if width<=8:
                    comparison["original_bound_width8"] = [lo,hi,left]
                if first is None and (hi<Fraction(1,2) or lo>Fraction(1,2)):
                    first = dict(width=width,tables=count,unresolved=left,
                                 interval=[lo,hi],product_entries=entries)
            comparison.update(proxy=(1-Fraction(q,den))/2,corrections=defects,
                              first_strict_decision=first)
            for width in (8,10,12):
                q,a,b,_,_,left,_,_ = next(audit(f,v,picked,0,relax=width))
                lo,hi = probability_interval(q,a,b,den)
                rows.append((lo,hi))
                comparison[f"envelope_width{width}"] = [lo,hi,left]
            lows = highs = 0
            cells = restriction_pair(f,v,*picked) if picked else [(f,v)]
            for phase,live in cells:
                lo,hi,_ = prepare_gap(phase,live,0,8)
                lows += lo
                highs += hi
            direct = probability_interval(0,lows,highs,den)
            rows.append(direct)
            comparison["direct_width8"] = direct

        # Post hoc diagnostic only. Neither selection nor certification sees p.
        p = reference(gates,output)[0]
        assert all(lo<=p<=hi for lo,hi in rows)
        histogram = Counter()
        for candidate in pairs:
            q = sum(quadratic_gap({t for t in h if t.bit_count()<3},w)
                    for h,w in restriction_pair(f,v,*candidate))
            histogram[(1-Fraction(q,den))/2] += 1
        report.update(reference=p, tested_pairs=len(pairs),
                      close_proxies=sum(count for x,count in histogram.items()
                                        if abs(x-p)<Fraction(1,6)),
                      best_observed_absolute_error=min(abs(x-p) for x in histogram))
        print(json.dumps(report,default=str),flush=True)


if __name__ == '__main__':
    checks()
    run()
