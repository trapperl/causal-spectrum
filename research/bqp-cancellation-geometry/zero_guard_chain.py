"""Additive deterministic decision for path-product frequencies controlling distant pairs."""
from collections import defaultdict
from fractions import Fraction
from itertools import permutations, product

from bqp_experiment_v5 import bitlist, toggle
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate


def path_charts(triples):
    """A loose path of triangles has two orientations and two endpoint ambiguities."""
    if not triples:
        return
    if len(triples)==1:
        for a,x,b in permutations(bitlist(next(iter(triples)))):
            yield [a,b],[x]
        return
    incidence = defaultdict(list)
    for t in triples:
        for axis in bitlist(t):
            incidence[axis].append(t)
    if any(len(ts)>2 for ts in incidence.values()):
        return
    adj = {t:set() for t in triples}
    for ts in incidence.values():
        if len(ts)==2:
            a,b = ts
            if b in adj[a]:  # two repeated axes in a pair of triangles
                return
            adj[a].add(b)
            adj[b].add(a)
    ends = [t for t in adj if len(adj[t])==1]
    if len(ends)!=2 or any(len(ns) not in (1,2) for ns in adj.values()):
        return
    for start in ends:
        order = [start]
        prev = None
        while True:
            succ = adj[order[-1]] - {prev}
            if not succ:
                break
            prev = order[-1]
            order.append(next(iter(succ)))
        if len(order)!=len(triples):
            return
        joints = [a & b for a,b in zip(order,order[1:])]
        for left,right in product(bitlist(order[0]^joints[0]),bitlist(order[-1]^joints[-1])):
            z = [left,*joints,right]
            yield z,[t ^ z[i] ^ z[i+1] for i,t in enumerate(order)]


def recover(first, second, n, shift):
    check_phase(first,n,3)
    check_phase(second,n,4)
    if shift.bit_count()!=1:
        raise Unsupported("requires a single selector shift")
    pairs = [t for t in first if t.bit_count()==2]
    if len(pairs)!=1 or not pairs[0] & shift:
        raise Unsupported("missing selector pair")
    pair = pairs[0]
    triples = first - {pair}
    if any(t.bit_count()!=3 or t & pair for t in triples):
        raise Unsupported("unexpected first-phase term")
    j = set(derivative(second,shift)) ^ {pair ^ shift}
    offset = 0 in j
    j.discard(0)
    for z,x in path_charts(triples):
        positions = {v:i for i,v in enumerate(z)}
        private = sum(x)
        by_guard = {}
        good = True
        for term in j:
            guard = term & private
            if guard:
                if guard.bit_count()!=1 or guard in by_guard:
                    good = False
                    break
                by_guard[guard] = term ^ guard
        if not good:
            continue
        dest = []
        reconstructed = set()
        for i,guard in enumerate(x):
            if guard not in by_guard:
                dest.append(None)
                continue
            ends = by_guard[guard]
            other = ends ^ z[i]
            if not ends & z[i] or (other and other not in positions):
                break
            dest.append(positions[other] if other else i)
            toggle(reconstructed,ends)
            toggle(reconstructed,ends | guard)
        if len(dest)==len(x) and reconstructed==j:
            return tuple(dest),offset
    raise Unsupported("no oriented zero-guard path in this layout")


def graph_data(dest):
    """Simple readout graph, retaining both source orientations if they coincide."""
    edges = defaultdict(list)
    for p,q in enumerate(dest):
        if q is not None and p!=q:
            edges[min(p,q),max(p,q)].append(p)
    return edges


def matching_cover(edges):
    occupied = set()
    matching = []
    neighbors = defaultdict(set)
    for a,b in sorted(edges):
        neighbors[a].add(b)
        neighbors[b].add(a)
        if a not in occupied and b not in occupied:
            matching.append((a,b))
            occupied.update((a,b))
    cover = occupied.copy()
    for v in sorted(occupied,key=lambda v:(len(neighbors[v]),v)):
        if neighbors[v]<=cover:
            cover.remove(v)
    return matching, sorted(cover),neighbors


def witnesses(dest, edges, matching, neighbors):
    """Pack induced readout pairs with independent local pinning events."""
    m = len(dest)
    patterns = {}
    for edge in matching:
        sources = edges[edge]
        p = min(sources)
        if not 2<=p<=m-2:
            continue
        q = edge[0]+edge[1]-p
        # p=0 as a bit value, while p+1,p+2 are both one. V_(p+2)=1
        # and V_(p+1)=0 certify that the value at p is zero on the full fiber.
        ones = {p+1,p+2,q}
        if len(sources)==2:
            ones.add(q+1)                # turn the reverse guard off
        else:
            neighbor = next(t for t in (q-1,q+1) if 0<=t<=m and t!=p)
            ones.add(neighbor)
        patterns[edge] = (p, frozenset(ones))
    owner = {v:e for e in patterns for v in e}
    conflicts = {e:{owner[w] for v in e for w in neighbors[v] if w in owner and owner[w]!=e}
                 for e in patterns}
    induced = []
    while conflicts:
        e = min(conflicts,key=lambda e:(len(conflicts[e]),e))
        induced.append(e)
        drop = {e} | conflicts[e]
        for removed in drop:
            for adj in conflicts[removed] - drop:
                conflicts[adj].discard(removed)
        for removed in drop:
            del conflicts[removed]
    used = set()
    selected = []
    for e in induced:
        zero,ones = patterns[e]
        sites = {zero} | ones
        if used.isdisjoint(sites):
            selected.append((e,zero,ones))
            used.update(sites)
    return selected


def cell_count(dest, cover, z, lam, guard_values):
    """Count a with g(a+d)=g(a), using a transfer on the last two input bits."""
    m = len(dest)
    fixed = [0]*(m+1)
    local = [0]*(m+1)
    for p in cover:
        fixed[p] = int(p in lam)
    phase = len(z & lam)%2
    for p,q in enumerate(dest):
        if q is None:
            continue
        if p in cover:
            if not guard_values[p]:
                if q in cover:
                    phase ^= int(p in z and q in z)
                else:
                    fixed[q] ^= int(p in z)
        else:
            local[p] = int(q==p or q in z)
    def displacement(p, a, next_a):
        return fixed[p] ^ (local[p] & (1 ^ (a & next_a)))
    # State (a_i,b_i,a_(i+1)); b_i is now known from a_i,a_(i+1).
    states = defaultdict(int)
    for a,next_a in product(range(2),repeat=2):
        v = a & next_a
        if 0 not in guard_values or guard_values[0]==v:
            states[a,a ^ displacement(0,a,next_a),next_a] += 1
    for i in range(1,m+1):
        updated = defaultdict(int)
        for (prev,bprev,a),weight in states.items():
            for nxt in ((0,) if i==m else (0,1)):
                if i in guard_values and guard_values[i]!=(a & nxt):
                    continue
                b = a ^ displacement(i,a,nxt)
                if (bprev & b)==(prev & a):
                    updated[a,b,nxt] += weight
        states = updated
    return (-1)**phase * sum(states.values())


def exact_cover_mean(dest, cover):
    C = set(cover)
    guards = [i for i in cover if i<len(dest) and dest[i] is not None]
    total = 0
    for zbits in product(range(2),repeat=len(cover)):
        z = {v for v,b in zip(cover,zbits) if b}
        for lbits in product(range(2),repeat=len(cover)):
            lam = {v for v,b in zip(cover,lbits) if b}
            for w in product(range(2),repeat=len(guards)):
                total += cell_count(dest,C,z,lam,dict(zip(guards,w)))
    return Fraction(total,1 << (len(dest)+1+len(cover)))


def exact_span_mean(dest, width):
    """Standard finite-window contraction. Each site stores (a,b,u) as three bits."""
    m = len(dest)
    ending = [[] for _ in range(m+1)]
    for p,q in enumerate(dest):
        if q is not None:
            ending[max(p+1,q)].append((p,q))
    keep = (1 << (3*width))-1
    states = {0:1}
    for j in range(m+1):
        updated = defaultdict(int)
        for past,weight in states.items():
            for site in range(8):
                word = (past << 3) | site
                a,b,u = site & 1,(site >> 1) & 1,(site >> 2) & 1
                if j and (a & past) != (b & (past >> 1)):
                    continue
                sign = (a^b) & u
                for p,q in ending[j]:
                    left = word >> (3*(j-p))
                    right = word >> (3*(j-p-1))
                    remote = word >> (3*(j-q))
                    sign ^= (1 ^ (left & right & 1)) & (left >> 2) & (remote >> 2) & 1
                updated[word & keep] += weight*(1-2*sign)
        states = updated
    return Fraction(sum(states.values()),1 << (2*(m+1)))


def evaluate(dest, error_bits=3):
    """Return certified probability interval. Its radius is at most 2^(-error_bits-1)."""
    if error_bits < 1 or not dest or any(q is not None and not 0<=q<=len(dest) for q in dest):
        raise ValueError("invalid chain or precision")
    edges = graph_data(dest)
    matching,cover,neighbors = matching_cover(edges)
    events = witnesses(dest,edges,matching,neighbors)
    bound = Fraction(1)
    for _,_,ones in events:
        bound *= 1-Fraction(1,1 << (len(ones)+2))
    if bound <= Fraction(1,1 << error_bits):
        return Certificate("zero guards: induced-pair bound",(1-bound)/2,(1+bound)/2)
    width = max([1]+[max(p+1,q)-min(p,q) for p,q in enumerate(dest) if q is not None])
    fixed_guards = sum(p<len(dest) and dest[p] is not None for p in cover)
    if 3*width < 2*len(cover)+fixed_guards:
        mean = exact_span_mean(dest,width)
        method = "zero guards: exact path window"
    else:
        mean = exact_cover_mean(dest,cover)
        method = "zero guards: exact cover transfer"
    p = (1-mean)/2
    return Certificate(method,p,p)


def solve(gates, output, error_bits=3):
    for data,prefix,m1,middle,m2,measured,flip in phase_blocks(gates,output):
        try:
            n = len(data)
            s = sum(1 << i for i,w in enumerate(data) if w in measured)
            dest, offset = recover(predicate(data,prefix[n:],m1),predicate(data,middle,m2),n,s)
        except Unsupported:
            continue
        ans = evaluate(dest,error_bits)
        if flip ^ offset:
            return Certificate(ans.method,1-ans.upper,1-ans.lower)
        return ans
    raise Unsupported("no verified zero-guard chain layout")
