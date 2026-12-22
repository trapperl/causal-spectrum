"""Compile one measurement from native gates. No benchmark or reference imports."""
from fractions import Fraction as F
from heapq import heapify, heappop, heappush

from bqp_experiment_v5 import (bitlist, cone, decision_polynomial, normalize, parity)


def _mul(a, b):
    """Real signed word (-1)^s X^x Z^z. The order matters."""
    x, z, s = a
    u, v, t = b
    return x ^ u, z ^ v, s ^ t ^ parity(z & u)


def _anti(a, b):
    return parity((a[0] & b[1]) ^ (a[1] & b[0]))


class _Frame:
    """Track C^T X_i C and C^T Z_i C online for the Clifford subsequence."""
    def __init__(self, n):
        self.x = [(1 << i, 0, 0) for i in range(n)]
        self.z = [(0, 1 << i, 0) for i in range(n)]

    def apply(self, gate):
        name, i, *rest = gate
        if name == 'H':
            self.x[i], self.z[i] = self.z[i], self.x[i]
        elif name == 'X':
            x,z,s = self.z[i]
            self.z[i] = x,z,s ^ 1
        elif name == 'CX':
            j, = rest
            self.x[i] = _mul(self.x[i], self.x[j])
            self.z[j] = _mul(self.z[i], self.z[j])
        else:
            raise ValueError(gate)


class _Conflict(Exception):
    pass


class _Group:
    """Independent X displacements, plus diagonal checks for commutation."""
    def __init__(self):
        self.shifts = {}
        self.diag = {}
        self.generators = []
        self.cache = {}
        self.comparisons = 0

    def reduce(self, p):
        # Multiply generators on the right. Save their coordinate mask in m.
        m = 0
        while p[0]:
            row = self.shifts.get(p[0].bit_length())
            if row is None:
                break
            a, bit = row
            p = _mul(p, a)
            m ^= bit
        return p, m

    def declare(self, word):
        if word in self.cache:
            return self.cache[word]
        p, m = self.reduce(word)
        x,z,s = p
        if x:
            # An independent displacement. Its possible sign is in the word.
            self._insert(p)
            bit = 1 << (1+len(self.shifts))
            self.shifts[x.bit_length()] = p, bit
            m ^= bit
        else:
            # Products may have changed a sign. A diagonal word acts by that
            # sign on zero and on its entire orbit under this commuting group.
            m ^= s
            while z:
                j = z.bit_length()
                if j not in self.diag:
                    self._insert((0,z,0))
                    self.diag[j] = z
                    break
                z ^= self.diag[j]
        self.cache[word] = m
        return m

    def _insert(self, p):
        for a in self.generators:
            self.comparisons += 1
            if _anti(a,p):
                raise _Conflict
        self.generators.append(p)


class _Quadratic:
    """Bit 0 is the constant, bit i>0 is a variable. Store a symmetric graph."""
    def __init__(self, n, linear=0):
        self.rows = [0]*(n+1)
        self.linear = linear

    def product(self, a, b):
        # Boolean product of affine forms. Equal variables collapse by x^2=x.
        self.linear ^= (a & b) ^ (b if a & 1 else 0) ^ (a if b & 1 else 0)
        u, v = a & ~1, b & ~1
        for p in bitlist(u):
            self.rows[p.bit_length()-1] ^= v
        for p in bitlist(v):
            self.rows[p.bit_length()-1] ^= u

    def average(self):
        """Destructive binary elimination. Return the normalized sign and pair count."""
        pairs = 0
        for i in range(1,len(self.rows)):
            if not self.rows[i]:
                continue
            x = 1 << i
            y = self.rows[i] & -self.rows[i]
            j = y.bit_length()-1
            a = (self.rows[i] ^ y) | int(bool(self.linear & x))
            b = (self.rows[j] ^ x) | int(bool(self.linear & y))
            for p in bitlist(a & ~1):
                self.rows[p.bit_length()-1] ^= x
            for p in bitlist(b & ~1):
                self.rows[p.bit_length()-1] ^= y
            self.rows[i] = self.rows[j] = 0
            self.linear &= ~(x | y)
            self.product(a,b)
            pairs += 1
        if self.linear & ~1:
            return F(0), pairs
        return F(-1 if self.linear else 1, 1 << pairs), pairs


def _collect(gates, output, stats):
    """A joint coordinate system for all nonlinear predicates in the input frame."""
    index = {q:i for i,q in enumerate(sorted({output} | {q for g in gates for q in g[1:]}))}
    frame = _Frame(len(index))
    group = _Group()
    triples = []
    try:
        for gate in gates:
            op, *qs = gate
            ids = tuple(index[i] for i in qs)
            if op != 'CCX':
                frame.apply((op,*ids))
                continue
            a,b,t = ids
            words = frame.z[a],frame.z[b],frame.x[t]
            forms = tuple(group.declare(w) for w in words)
            triples.append((words,forms))
    finally:
        stats.update(checks=group.comparisons, shifts=len(group.shifts),
                     generators=len(group.generators), collected=len(triples))
    terminal = frame.z[index[output]]
    residual, mask = group.reduce(terminal)
    # P sends the entire orbit away from zero if its shift lies outside the span.
    if residual[0]:
        stats['disjoint'] = True
        return F(0)
    q = _Quadratic(len(group.shifts), mask ^ residual[2])
    active = 0
    for words,(a,b,c) in triples:
        u,v,w = (_anti(terminal, t) for t in words)
        # Difference of abc and (a+u)(b+v)(c+w), toggling one factor at a time.
        # Use commutation of the original words, before zero-input reduction.
        if u: q.product(b,c)
        if v: q.product(a ^ u,c)
        if w: q.product(a ^ u,b ^ v)
        active += int(bool(u or v or w))
    stats.update(active=active, edges=sum(r.bit_count() for r in q.rows)//2)
    value, stats['pairs'] = q.average()
    return value


class _Budget(Exception):
    pass


def _fold(poly, live, stats):
    """Eliminate paired variables exactly before making any table.
    Keep only replacements that never increase the term count.
    """
    p = set(poly)
    support = [set() for _ in range(live.bit_count())]
    scale = 0

    def toggle(m):
        if m in p:
            p.remove(m)
            for t in bitlist(m):
                support[t.bit_length()-1].remove(m)
        else:
            p.add(m)
            for t in bitlist(m):
                support[t.bit_length()-1].add(m)

    for m in p:
        for t in bitlist(m):
            support[t.bit_length()-1].add(m)
    queue = [m for m in p if m.bit_count() == 2]
    heapify(queue)
    pending = set(queue)
    while queue:
        m = heappop(queue)
        pending.remove(m)
        if m not in p:
            continue
        x = m & -m
        y = m ^ x
        a = support[x.bit_length()-1]
        b = support[y.bit_length()-1]
        if (len(a)-1)*(len(b)-1) > len(a)+len(b)-1 or len(a & b)>1:
            continue
        # Summing x first enforces y=L. Summing y contributes a factor two.
        left = [v ^ x for v in a if v != m]
        right = [v ^ y for v in b if v != m]
        if left and right and max(v.bit_count() for v in left)+max(
                v.bit_count() for v in right) > 4:
            continue
        affected = 0
        for v in a | b:
            toggle(v)
            affected |= v
        for u in left:
            for v in right:
                toggle(u | v)
        live ^= m
        scale += 1
        for bit in bitlist(affected ^ m):
            for pair in support[bit.bit_length()-1]:
                if pair.bit_count() == 2 and pair not in pending:
                    pending.add(pair)
                    heappush(queue,pair)
    # Isolated variables contribute 2 each. Renumber all nontrivial variables.
    active = 0
    for m in p:
        active |= m
    rename = {x:1 << j for j,x in enumerate(bitlist(active))}
    stats.update(folds=scale, free=(live ^ active).bit_count())
    scale += stats['free']
    return (frozenset(sum(rename[x] for x in bitlist(m)) for m in p),
            (1 << len(rename))-1, scale)


def _signed_sum(poly, live, h, entries, width, stats):
    """Contract one closed path polynomial. A factor is an integer truth table.
    Use a min-degree heap on the variables and preserve all overlap in each bucket.
    """
    assert h % 2 == 0
    n = live.bit_count()
    stats.update(variables=n, monomials=len(poly), entries=0, width=0)
    buckets = [set() for _ in range(n)]
    tables = {}
    serial = 0
    scalar = -1 if 0 in poly else 1

    def add(scope, table):
        nonlocal serial
        serial += 1
        tables[serial] = scope, table
        for i in scope:
            buckets[i].add(serial)

    for monomial in sorted(poly-{0}):
        indices = tuple(t.bit_length()-1 for t in bitlist(monomial))
        # A sign monomial is negative only on the all-ones label.
        add(indices, [1]*((1 << len(indices))-1)+[-1])

    def neighbors(i):
        scope = {i}
        for f in buckets[i]:
            scope.update(tables[f][0])
        return scope

    degrees = [len(neighbors(i)) for i in range(n)]
    heap = [(d,i) for i,d in enumerate(degrees)]
    heapify(heap)
    while heap:
        k,i = heappop(heap)
        if k != degrees[i]:
            continue
        degrees[i] = 0
        other = tuple(sorted(neighbors(i)-{i}))
        stats['width'] = max(stats['width'], k)
        if k > width or stats['entries']+(1 << k) > entries:
            raise _Budget
        stats['entries'] += 1 << k
        where = {t:j for j,t in enumerate((i,)+other)}
        values = [1]*(1 << k)
        for fid in sorted(buckets[i]):
            scope, factor = tables.pop(fid)
            for t in scope:
                buckets[t].remove(fid)
            # Project whole-bucket assignments onto this factor's indices.
            positions = [0]*k
            for j,t in enumerate(scope):
                positions[where[t]] = 1 << j
            offsets = [0]
            for bit in positions:
                offsets += [v | bit for v in offsets]
            for j,offset in enumerate(offsets):
                values[j] *= factor[offset]
        reduced = [values[j]+values[j+1] for j in range(0,1 << k,2)]
        if not other:
            scalar *= reduced[0]
            if not scalar:
                return F(0)
        else:
            add(other,reduced)
            for v in other:
                d = len(neighbors(v))
                if d != degrees[v]:
                    degrees[v] = d
                    heappush(heap,(d,v))
    assert not tables
    return F(scalar, 1 << (h//2))


def solve(circuit, output=0, *, entries=2_000_000, width=16, fallback=True):
    """Compile one observable. Return an exact probability or abstain.
    Entries and width limit the second method. The commuting method is polynomial.
    """
    if any(type(v) is not int or v < 0 for v in (width,entries)):
        raise ValueError('nonnegative integer limits required')
    g = cone(normalize(circuit,output,0),output)
    stats = dict(gates=len(g), triples=sum(t[0]=='CCX' for t in g))
    try:
        sign = _collect(g,output,stats)
        method = 'commuting'
    except _Conflict:
        if not fallback:
            return dict(label='UNRESOLVED',reason='noncommuting',stats=stats)
        poly, live, h = decision_polynomial(g,output)
        stats['original_variables'] = live.bit_count()
        poly, live, scale = _fold(poly,live,stats)
        try:
            sign = _signed_sum(poly,live,h,entries,width,stats)*(1 << scale)
        except _Budget:
            return dict(label='UNRESOLVED',reason='contraction limit',stats=stats)
        method = 'contraction'
    if not -1 <= sign <= 1:
        raise ArithmeticError('sign outside the unit interval')
    p = (1-sign)/2
    label = 'NO' if 3*p <= 1 else 'YES' if 3*p >= 2 else 'GAP'
    return dict(label=label, probability=p, sign=sign, method=method, stats=stats)
