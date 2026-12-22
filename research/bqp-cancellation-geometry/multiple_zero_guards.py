"""Deterministic additive evaluation for a fixed number of arbitrary pairs per path guard."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import bitlist, toggle
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate
from pinned_quadratic import uniform_mean
from zero_guard_chain import matching_cover, path_charts


def readout_charts(first, second, n, shift, cap):
    check_phase(first,n,3)
    check_phase(second,n,4)
    pairs = [t for t in first if t.bit_count()==2]
    if shift.bit_count()!=1 or len(pairs)!=1 or not pairs[0] & shift:
        raise Unsupported("missing isolated selector pair")
    pair = pairs[0]
    triples = first - {pair}
    if any(t.bit_count()!=3 or t & pair for t in triples):
        raise Unsupported("unexpected first phase")
    j = set(derivative(second,shift)) ^ {pair ^ shift}
    offset = 0 in j
    j.discard(0)
    for axes,guards in path_charts(triples):
        position = {axis:i for i,axis in enumerate(axes)}
        index = {axis:i for i,axis in enumerate(guards)}
        private = sum(guards)
        terms = [[] for _ in guards]
        check = set()
        for term in sorted(j):
            v = term & private
            if not v:
                continue
            ends = list(bitlist(term ^ v))
            if v not in index or len(ends) not in (1,2) or any(u not in position for u in ends):
                break
            row = terms[index[v]]
            row.append(tuple(sorted((position[ends[0]],position[ends[-1]]))))
            if len(row)>cap:
                break
            toggle(check,term)
            toggle(check,term ^ v)
        else:
            if check==j:
                yield terms,offset


def recover(first, second, n, shift, cap):
    for chart in readout_charts(first,second,n,shift,cap):
        return chart
    raise Unsupported("no path with the requested per-guard budget")


@dataclass(frozen=True)
class Switch:
    pair: tuple
    guard: int
    sites: frozenset  # includes the free switch itself; all but two sites are fixed to one


def switches(rows, edges, matching):
    m = len(rows)
    representatives = {}
    for edge in matching:
        p = next((p for p in edges[edge] if 3<=p<=m-2),None)
        if p is not None:
            representatives.setdefault(p,edge)
    owner = {v:p for p,edge in representatives.items() for v in edge}
    conflicts = {p:set() for p in representatives}
    for p,edge in representatives.items():
        for i,j in rows[p]:
            if i==j or (i,j)==edge:
                continue
            for v in (i,j):
                q = owner.get(v)
                if q is not None and q!=p:
                    conflicts[p].add(q)
                    conflicts[q].add(p)
    pool = []
    while conflicts:
        p = min(conflicts,key=lambda p:(len(conflicts[p]),p))
        pool.append(p)
        drop = conflicts[p] | {p}
        for q in drop:
            for other in conflicts[q]-drop:
                conflicts[other].discard(q)
        for q in drop:
            del conflicts[q]
    used = set()
    result = []
    for p in pool:
        window = set(range(p-3,p+3))
        sites = window.copy()
        for v in representatives[p]:
            if v not in window:
                sites.update((v,v-1 if v else 1))
        if sites.isdisjoint(used):
            result.append(Switch(representatives[p],p,frozenset(sites)))
            used.update(sites)
    return result


def cover_cell(rows, cover, z, lam, a):
    """Return sign exponent and the mask of violated edge-product constraints."""
    v = a & (a >> 1)
    flip = lam
    phase = (z & lam).bit_count() % 2
    for p,edges in enumerate(rows):
        if (v >> p) & 1:
            continue
        for i,j in edges:
            x,y = 1 << i, 1 << j
            if i==j and not x & cover:
                flip ^= x
            elif x & cover and y & cover:
                phase ^= int(bool(x & z) and bool(y & z))
            elif x & cover:
                if z & x:
                    flip ^= y
            else:
                assert y & cover
                if z & y:
                    flip ^= x
    b = a ^ flip
    return phase,v ^ (b & (b >> 1))


def subsets(mask):
    s = mask
    while True:
        yield s
        if not s:
            break
        s = (s-1) & mask


def cover_mean(rows, cover_vertices, error_bits):
    n = len(rows)+1
    c = len(cover_vertices)
    cover = sum(1 << v for v in cover_vertices)
    mask = (1 << n)-1
    total,err = Fraction(0),Fraction(0)
    for lam in subsets(cover):
        def exact():
            signed = 0
            for a in range(1 << n):
                for z in subsets(cover):
                    phase,miss = cover_cell(rows,cover,z,lam,a)
                    if not miss:
                        signed += 1-2*phase
            return Fraction(signed,1 << (n+c))
        def sign_at(point):
            a = point & mask
            z = (point >> n) & cover
            t = point >> (2*n)
            phase,miss = cover_cell(rows,cover,z,lam,a)
            return phase ^ ((t & miss).bit_count()%2)
        term,budget = uniform_mean(3*n,7,error_bits+c,n+c,exact,sign_at)
        total += term
        err += budget
    return total,err


def endpoint_mean(rows, endpoints):
    """Fix every readout frequency; the remaining signed count has two path states."""
    mask = sum(1 << v for v in endpoints)
    total = 0
    for z in subsets(mask):
        coefficients = [sum(bool(z & (1 << i)) and bool(z & (1 << j)) for i,j in row)%2
                        for row in rows]
        for lam in subsets(mask):
            counts = [1,1]
            for p,coef in enumerate(coefficients):
                updated = [0,0]
                for a in (0,1):
                    b = a ^ ((lam >> p) & 1)
                    for nxt in (0,1):
                        v = a & nxt
                        if v == (b & (nxt ^ ((lam >> (p+1)) & 1))):
                            updated[nxt] += counts[a]*(1-2*(coef & (1^v)))
                counts = updated
            total += sum(counts)*(1-2*((lam & z).bit_count()%2))
    return Fraction(total,1 << (len(rows)+1+len(endpoints)))


def prepare(rows, cap):
    if cap<1 or not rows:
        raise ValueError("positive fan-out cap and nonempty path required")
    canonical = []
    for row in rows:
        terms = set()
        for i,j in row:
            if not (0<=i<=len(rows) and 0<=j<=len(rows)):
                raise ValueError("endpoint outside the path")
            toggle(terms,tuple(sorted((i,j))))
        if len(terms)>cap:
            raise Unsupported("guard exceeds fan-out cap")
        canonical.append(tuple(sorted(terms)))
    return canonical


def evaluate(rows, error_bits=3, cap=2):
    if error_bits<1:
        raise ValueError("positive precision required")
    rows = prepare(rows,cap)
    edges = defaultdict(list)
    for p,row in enumerate(rows):
        for i,j in row:
            if i!=j:
                edges[i,j].append(p)
    matching,cover,_ = matching_cover(edges)
    packed = switches(rows,edges,matching)
    bound = Fraction(1)
    for event in packed:
        bound *= 1-Fraction(1,1 << (len(event.sites)+2))
    if bound<=Fraction(1,1 << error_bits):
        return Certificate("quadratic rank under independent switches",(1-bound)/2,(1+bound)/2)
    endpoints = {v for row in rows for pair in row for v in pair}
    if len(endpoints)<=len(cover)+len(rows).bit_length() and 2*len(endpoints)<len(rows)+1+2*len(cover):
        mean = endpoint_mean(rows,endpoints)
        p = (1-mean)/2
        return Certificate("exact readout endpoint transfer",p,p)
    mean,err = cover_mean(rows,cover,error_bits)
    return Certificate("multi-guard cover",max(Fraction(0),(1-mean-err)/2),
                       min(Fraction(1),(1-mean+err)/2))


def solve(gates, output, error_bits=3, cap=2):
    if cap<1 or error_bits<1:
        raise ValueError("positive precision and fan-out cap required")
    for data,prefix,m1,middle,m2,measured,flip in phase_blocks(gates,output):
        try:
            shift = sum(1 << i for i,w in enumerate(data) if w in measured)
            rows,offset = recover(predicate(data,prefix[len(data):],m1),predicate(data,middle,m2),len(data),shift,cap)
        except Unsupported:
            continue
        result = evaluate(rows,error_bits,cap)
        if flip ^ offset:
            return Certificate(result.method,1-result.upper,1-result.lower)
        return result
    raise Unsupported("no certified multi-guard layout")
