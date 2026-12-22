"""Reduce an output on certified local supports and chain one-wire prefix reductions."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product
from math import gcd

from bqp_experiment_v5 import bitlist, cone, normalize, substitute
from cancellation_geometry_v69 import Certificate
from prefix_interface import decide as previous_decide
from transported_charge import compact_gates


def primitive(vector):
    divisor = gcd(*vector)
    return tuple(v//divisor for v in vector) if divisor > 1 else tuple(vector)


def independent(columns, size):
    """Retain independent generated columns. Elimination rows are temporary."""
    pivots, basis = {}, []
    for column in columns:
        row = primitive(column)
        original = row
        for i in range(size):
            if not row[i]:
                continue
            if i not in pivots:
                pivots[i] = row
                basis.append(original)
                break
            other = pivots[i]
            row = primitive(tuple(other[i]*a-row[i]*b for a,b in zip(row, other)))
        if len(basis) == size:
            return tuple(tuple(int(i==j) for i in range(size)) for j in range(size))
    return tuple(basis)


@dataclass(frozen=True)
class Block:
    wires: tuple
    basis: tuple

    def support(self):
        return tuple(i for i, row in enumerate(zip(*self.basis)) if any(row))


def tensor(blocks):
    if len(blocks) == 1:
        return blocks[0]
    wires = tuple(sorted(q for block in blocks for q in block.wires))
    coords = [[wires.index(q) for q in block.wires] for block in blocks]
    tables = [[sum(((x >> j)&1) << i for i,j in enumerate(pos))
               for x in range(1 << len(wires))] for pos in coords]
    basis = []
    for columns in product(*(b.basis for b in blocks)):
        vec = [1]*(1 << len(wires))
        for col,table in zip(columns,tables):
            vec = [v*col[idx] for v,idx in zip(vec,table)]
        basis.append(tuple(vec))
    return Block(wires, tuple(basis))


def advance(block, gate):
    """Over an untracked exterior, keep the span of computational gate slices."""
    name,*qs = gate
    target = qs[-1]
    size = 1 << len(block.wires)
    controls = sum(1 << block.wires.index(q) for q in qs[:-1] if q in block.wires)
    inside = target in block.wires
    bit = 1 << block.wires.index(target) if inside else 0
    images = []
    for v in block.basis:
        if name == 'H':
            images.append([v[x & ~bit] + (-1 if x & bit else 1)*v[x | bit] for x in range(size)])
        elif inside:
            images.append([v[x ^ bit] if x & controls == controls else v[x] for x in range(size)])
            if any(q not in block.wires for q in qs[:-1]):
                images.append(v)
        else:
            # An outside target can record whether this local control predicate holds.
            for flag in (False, True):
                images.append([a if (x & controls == controls) == flag else 0 for x,a in enumerate(v)])
    return Block(block.wires, independent(images,size))


def support_history(gates, n, bits, cap, *, keep_spaces=False):
    owner = {q: Block((q,), ((0,1) if bits >> q & 1 else (1,0),)) for q in range(n)}
    rows = {}
    def remember(block):
        if keep_spaces:
            return block
        if block not in rows:
            rows[block] = (block.wires,block.support())
        return rows[block]
    def snapshot():
        return tuple(remember(owner[q]) for q in range(n) if owner[q].wires[0] == q)
    history = [snapshot()]
    for gate in gates:
        blocks = list(dict.fromkeys(owner[q] for q in gate[1:]))
        if sum(len(b.wires) for b in blocks) <= cap:
            blocks = [tensor(blocks)]
        for block in blocks:
            moved = advance(block,gate)
            owner.update(dict.fromkeys(moved.wires,moved))
        history.append(snapshot())
    return history


@lru_cache(maxsize=8192)
def local_chart(wires, support):
    """Degree-filtered monomial basis for functions on the allowed local rows."""
    dim = 1 << len(wires)
    mask = sum(1 << q for q in wires)
    lift = [sum(1 << q for j,q in enumerate(wires) if s >> j & 1) for s in range(dim)]
    pivots, chart = {}, {}
    for mono in sorted(range(dim), key=lambda m:(m.bit_count(),m)):
        col = sum(1 << i for i,x in enumerate(support) if x & mono == mono)
        coeff = 0
        while col:
            idx = col.bit_length()-1
            if idx not in pivots:
                pivots[idx] = col, coeff ^ (1 << mono)
                coeff = 1 << mono
                break
            vec, rep = pivots[idx]
            col ^= vec
            coeff ^= rep
        chart[lift[mono]] = tuple(lift[b.bit_length()-1] for b in bitlist(coeff))
    return mask, chart


class Cut:
    def __init__(self, snapshot):
        self.charts = [local_chart(w,s) for w,s in snapshot if len(s) < 1 << len(w)]
        self.literal_forms = {}

    def reduce(self, poly):
        terms = set(poly)
        for mask, chart in self.charts:
            reduced = set()
            for monomial in terms:
                outside = monomial & ~mask
                reduced.symmetric_difference_update(outside | r for r in chart[monomial & mask])
            terms = reduced
        return frozenset(terms)

    def literals(self, form, n):
        if not self.literal_forms:
            for q in range(n):
                mono = 1 << q
                literal = self.reduce([mono])
                for flip in (0, 1):
                    key = literal ^ ({0} if flip else set())
                    self.literal_forms.setdefault(key,[]).append((q,flip))
        return self.literal_forms.get(form, ())


def pull(gate, poly):
    name,*sites = gate
    target = 1 << sites[-1]
    if name == 'H':
        return None if any(m & target for m in poly) else poly
    controls = sum(1 << q for q in sites[:-1])
    return substitute(poly,target,{target,controls})


class Analysis:
    def __init__(self,circuit,output=0,initial=0,*,block_cap=4,degree=3):
        if block_cap < 1 or degree < 1:
            raise ValueError("positive block and degree bounds required")
        gates = normalize(circuit,output,initial)
        self.sites = sorted({output,*(q for g in gates for q in g[1:])})
        self.gates = compact_gates(gates,self.sites)
        self.out = self.sites.index(output)
        self.bits = sum(((initial >> q)&1) << i for i,q in enumerate(self.sites))
        self.degree = degree
        self.n = len(self.sites)
        snapshots = support_history(self.gates,self.n,self.bits,block_cap)
        unique = {}
        self.cuts = []
        for s in snapshots:
            if s not in unique:
                unique[s] = Cut(s)
            self.cuts.append(unique[s])

    def transitions(self,end,wire):
        """Follow raw and support-reduced degree-bounded readouts. Emit exact reductions."""
        raw = frozenset({1 << wire})
        reduced = self.cuts[end].reduce(raw)
        if not reduced or reduced == {0}:
            yield end,None,int(0 in reduced)
            return
        for i in range(end-1,-1,-1):
            # The raw trajectory preserves identities that are easier to expose at a later cut.
            raw = pull(self.gates[i],raw) if raw is not None else None
            if raw is not None and any(m.bit_count()>self.degree for m in raw):
                raw = None
            reduced = pull(self.gates[i],reduced) if reduced is not None else None
            cut = self.cuts[i]
            if reduced is not None:
                reduced = cut.reduce(reduced)
                if any(m.bit_count()>self.degree for m in reduced):
                    reduced = None
            if raw is None and reduced is None:
                return
            forms = {reduced} if reduced is not None else set()
            if raw is not None:
                forms.add(cut.reduce(raw))
            for form in forms:
                if not form or form == {0}:
                    yield i,None,int(0 in form)
                    return
                for q,flip in cut.literals(form,self.n):
                    yield i,q,flip

    def decide(self,*,fallback=previous_decide):
        root = (len(self.gates),self.out,0)
        queue,seen = [root],{root}
        while queue:
            end,wire,flip = heappop(queue)
            if end == 0:
                p = Fraction(((self.bits >> wire)&1) ^ flip)
                return Certificate('reachable constant',p,p,cut=0)
            for cut,q,delta in self.transitions(end,wire):
                if q is None:
                    p = Fraction(flip ^ delta)
                    return Certificate('reachable constant',p,p,cut=cut)
                node = (cut,q,flip ^ delta)
                if node not in seen:
                    seen.add(node)
                    heappush(queue,node)
            # Each fallback sees an ordinary physical circuit with the original basis bits.
            if fallback is not None:
                cert = fallback(cone(self.gates[:end],wire),wire,self.bits)
                if cert.label != 'UNRESOLVED':
                    lo,hi = (1-cert.upper,1-cert.lower) if flip else (cert.lower,cert.upper)
                    return Certificate('reachable readout / '+cert.method,lo,hi,cut=end)
        return Certificate('no decisive reachable readout',Fraction(0),Fraction(1))


def decide(circuit,output=0,initial=0,*,block_cap=4,degree=3):
    return Analysis(circuit,output,initial,block_cap=block_cap,degree=degree).decide()
