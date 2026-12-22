"""Exact integer variable elimination, with optional signed-axis compression."""
import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
from random import Random
from statistics import median
from time import perf_counter

import numpy as np
from bqp_experiment_v5 import BudgetExceeded, bitlist
from bqp_modular_experiment import elimination_order, mod_gap, primes
from cancellation_geometry_v6 import exact_from_residues
from cancellation_geometry_v28_cases import HELDOUT_OFFSET, circuit_cases

LIMIT = (1 << 63) - 1


def magnitude(a):
    return max(abs(int(a.min())), abs(int(a.max())))


def pinned_order(order, pins):
    """Eliminate a forced bit immediately when one is available."""
    remaining = set(order)
    for scheduled in order:
        while pins:
            x = next(iter(pins))
            remaining.remove(x)
            yield x
        if scheduled in remaining:
            remaining.remove(scheduled)
            yield scheduled


def integer_gap(poly, order, *, normalize=False, compress=False, pinning=None, audit=None, pair_width=0):
    """Return the exact gap and counters. Inputs use the project's binary mask chart."""
    if pair_width:
        if pinning != 'immediate' or not 2 <= pair_width <= 6:
            raise ValueError('pair search requires immediate substitution and width 2 through 6')
        from cancellation_geometry_v36_pairs import find_pair, substitute
        order = tuple(order)
        rank = {x:i for i,x in enumerate(order)}
    factors = []
    unary = 0
    scalar = 1
    stats = Counter()
    for term in poly:
        qs = tuple(bitlist(term))
        if not qs:
            scalar = -scalar
        elif len(qs) == 1:
            unary ^= term
        else:
            table = np.ones((2,) * len(qs), dtype=np.int64)
            table.flat[-1] = -1
            factors.append((qs,table,1))
    pins = {}
    def append_factor(qs, table, maximum):
        factors.append((qs, table, maximum))
        if pinning and len(qs) == 1:
            if table[0] == 0 and table[1] != 0:
                pins[qs[0]] = 1
            elif table[1] == 0 and table[0] != 0:
                pins[qs[0]] = 0
        elif pair_width and 2 <= len(qs) <= pair_width:
            stats['pair_tables_checked'] += 1
            relation = find_pair(qs,table,rank)
            if relation is not None:
                x,y,flip = relation
                pins.setdefault(x,(y,flip))

    schedule = pinned_order(order, pins) if pinning == 'immediate' else order
    for x in schedule:
        touched = [f for f in factors if x in f[0]]
        factors = [f for f in factors if x not in f[0]]
        negative = bool(unary & x)
        unary &= ~x
        if not touched:
            if negative:
                return 0, stats
            scalar *= 2
            continue
        axes = sorted({b for qs,_,_ in touched for b in qs})
        if pinning and x in pins:
            value = pins.pop(x)
            is_pair = isinstance(value,tuple)
            if pair_width:
                # Stale proposals mentioning x will be rediscovered from the
                # restricted witness factor when that factor is reinserted.
                for b, pending in list(pins.items()):
                    if isinstance(pending,tuple) and pending[0] == x:
                        del pins[b]
            if is_pair:
                partner, flip = value
                stats['opposite_steps' if flip else 'equal_steps'] += 1
                if negative:
                    unary ^= partner
                value = flip
            else:
                stats['forced_steps'] += 1
            stats['bypassed_bucket_entries'] += 1 << len({b for q,_,_ in touched for b in q})
            if negative and value:
                scalar = -scalar
            for qs, table, maximum in touched:
                if is_pair:
                    rest, part = substitute(qs,table,x,partner,flip)
                else:
                    i = qs.index(x)
                    rest = qs[:i] + qs[i+1:]
                    part = np.asarray(np.moveaxis(table, i, 0)[value])
                first = int(part.flat[0])
                if not rest or np.all(part == first):
                    scalar *= first
                    if not scalar:
                        return 0, stats
                elif len(rest) == 1 and first == -int(part[1]):
                    scalar *= first
                    unary ^= rest[0]
                else:
                    append_factor(rest, part, maximum)
            continue
        if audit is not None:
            audit.start(x, touched)
        bound = 2  # two branches of the final sum or difference
        for _,_,maximum in touched:
            bound *= maximum
        wide = bound > LIMIT
        product = None
        for qs,table,_ in sorted(touched,key=lambda f:len(f[0])):
            view = table.reshape(tuple(2 if b in qs else 1 for b in axes))
            if product is None:
                product = view.astype(object) if wide else view
            else:
                product = product * view
        stats['wide_steps'] += int(wide)
        stats['product_entries'] += product.size
        i = axes.index(x)
        axes.pop(i)
        even, odd = np.moveaxis(product, i, 0)
        a = np.asarray(even - odd if negative else even + odd)
        maximum = magnitude(a)
        if not maximum:
            return 0, stats
        if not axes:
            scalar *= int(a)
            continue
        if wide and maximum <= LIMIT:
            a = a.astype(np.int64)
        if normalize:
            bits = int(np.bitwise_or.reduce(a.ravel()))
            shift = (bits & -bits).bit_length()-1
            if shift:
                a = a >> shift
                maximum >>= shift
                scalar <<= shift
                stats['extracted_bits'] += shift
        if compress:
            # Equal slices make the factor independent of this axis.
            # Opposite slices split off a unary sign used at that bit's elimination.
            for j in reversed(range(len(axes))):
                even, odd = np.moveaxis(a,j,0)
                if np.array_equal(even,odd):
                    stats['equal_axes'] += 1
                elif np.array_equal(even,-odd):
                    unary ^= axes[j]
                    stats['opposite_axes'] += 1
                else:
                    continue
                if audit is not None:
                    audit.removed(axes[j], np.array_equal(even,odd))
                axes.pop(j)
                a = np.asarray(even)
        if axes:
            append_factor(tuple(axes),a,maximum)
        else:
            scalar *= int(a)
    assert not factors and not unary
    return scalar, stats


def cached_crt(phase, mask, order, moduli):
    r, m = 0, 1
    for p in moduli:
        residue = mod_gap(phase, mask, order, p)
        r += m * ((residue-r)*pow(m,-1,p) % p)
        m *= p
        if m > 2 << mask.bit_count():
            return r if 2*r < m else r-m
    raise ValueError('insufficient primes')


def tests():
    rng = Random(34014)
    count = 0
    for n in range(9):
        choices = [m for m in range(1<<n) if m.bit_count() <= 3]
        for _ in range(24):
            phase = {m for m in choices if rng.randrange(5)==0}
            order = list(bitlist((1<<n)-1))
            rng.shuffle(order)
            truth = sum((-1)**(sum(x&m==m for m in phase)%2) for x in range(1<<n))
            for normalize in (False,True):
                for compress in (False,True):
                    assert integer_gap(phase,order,normalize=normalize,compress=compress)[0]==truth
                    count += 1
    # 80 independent leaf eliminations leave factors [2,0] on the same center.
    order = [1<<i for i in range(1,81)]+[1]
    for sign in (0,1):
        phase = {1|x for x in order[:-1]}
        if sign:
            phase.add(0)
        for norm in (False,True):
            for comp in (False,True):
                answer,stats = integer_gap(phase,order,normalize=norm,compress=comp)
                assert answer == (-1)**sign * (1<<80)
                assert bool(stats['wide_steps']) != norm
    print(f'PASS {count} small exact comparisons and 8 signed 80-bit overflow controls')


def run(repeats, fresh):
    offsets = [340000] if fresh else [0, HELDOUT_OFFSET]
    for offset in offsets:
        for seed,phase,mask,truth in circuit_cases(bool(offset),offset=offset):
            try:
                elimination_order(phase,mask,max_width=17)
            except BudgetExceeded:
                print(json.dumps(dict(seed=seed, skipped="width exceeds 17")),flush=True)
                continue
            times = defaultdict(list)
            counters = {}
            moduli = list(islice(primes(), mask.bit_count()//30+2))
            methods = ['crt','cached_crt','integer','normalized','compressed','both']
            for rep in range(repeats):
                start = perf_counter()
                order,width = elimination_order(phase,mask,max_width=17)
                order_time = perf_counter()-start
                for m in methods[rep%len(methods):]+methods[:rep%len(methods)]:
                    start = perf_counter()
                    if m=='crt':
                        answer,_,_ = exact_from_residues(phase,mask,max_width=17)
                    elif m=='cached_crt':
                        answer = cached_crt(phase,mask,order,moduli)
                    else:
                        answer,stats = integer_gap(phase,order,normalize=m in ('normalized','both'),
                                                   compress=m in ('compressed','both'))
                        counters[m] = dict(stats)
                    elapsed = perf_counter()-start
                    assert answer == truth
                    times[m].append(elapsed+(0 if m=='crt' else order_time))
            print(json.dumps(dict(seed=seed, residual_bits=mask.bit_count(), width=width,gap=truth,
                                  medians={m:median(t) for m,t in times.items()},
                                  samples=times,stats=counters)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tests',action='store_true')
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--repeats',type=int,default=6)
    args=parser.parse_args()
    if args.repeats<1:
        parser.error('repeats must be positive')
    if args.tests:
        tests()
    else:
        run(args.repeats,args.fresh)
