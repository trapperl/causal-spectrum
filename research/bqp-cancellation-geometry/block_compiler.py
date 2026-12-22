"""Find hidden cubic summands, then contract their quadratic interactions."""
from collections import Counter
from fractions import Fraction as F
from math import prod
from itertools import combinations, product

from bqp_experiment_v5 import (binary_kernel, bitlist, coordinate_reduce, normalize,
                               signed_components, substitute)
from function_compiler import Unsupported, compile_circuit as nested
from joint_compiler import _adaptive, _axis_pair, _slices, _triples, combine, shared_parity
from parity_sets import basis, find_parities, sliced_sum
from predictive_compiler import forecast, quadratic_sum


def _apply(cols, v):
    out = 0
    for b in bitlist(v):
        out ^= cols[b.bit_length()-1]
    return out


def _kernel(rows, n):
    # Dense pivot indices avoid hashing integer masks thousands of bits long.
    pivots = [0]*n
    for row in rows:
        while row:
            i = row.bit_length()-1
            if not pivots[i]:
                pivots[i] = row
                break
            row ^= pivots[i]
    out = []
    for i, p in enumerate(pivots):
        if not p:
            x = 1 << i
            for j in range(i+1, n):
                if (pivots[j] & x).bit_count() & 1:
                    x |= 1 << j
            out.append(x)
    return tuple(out)


def split_tensor(live, triples, stats):
    """Finest direct summands of an alternating trilinear form with zero radical.

    Output vectors are columns in the original coordinates. Solve separately
    on visibly disjoint pieces to avoid a needlessly large linear system.
    """
    result = []
    for component in sorted(signed_components(triples, live)):
        bits = list(bitlist(component))
        n = len(bits)
        pos = {x: i for i, x in enumerate(bits)}
        slices = [[0]*n for _ in bits]
        for m in triples:
            if m & component:
                i, j, k = (pos[x] for x in bitlist(m))
                for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                    slices[a][b] |= 1 << c
                    slices[a][c] |= 1 << b
        if _kernel((r for mat in slices for r in mat), n):
            raise ValueError('remove the cubic radical first')

        def equations():
            # Matrix A is encoded by n consecutive columns. B*A must be
            # alternating for each coordinate contraction B.
            for mat in slices:
                for i, row in enumerate(mat):
                    if row:
                        stats['matrix rows'] += 1
                        yield row << (n*i)
                    for j in range(i):
                        if row or mat[j]:
                            stats['matrix rows'] += 1
                            yield (row << (n*j)) ^ (mat[j] << (n*i))

        mask = (1 << n)-1
        def columns(a):
            return tuple((a >> (n*j)) & mask for j in range(n))

        center = _kernel(equations(), n*n)
        # Squaring is linear in this commutative algebra over GF(2).
        defects = {}
        for j, a in enumerate(center):
            cols = columns(a)
            square = sum(_apply(cols, v) << (n*i) for i, v in enumerate(cols))
            for b in bitlist(square ^ a):
                defects[b] = defects.get(b, 0) | (1 << j)
        projections = _kernel(defects.values(), len(center))
        pieces = [tuple(1 << j for j in range(n))]
        for selector in projections:
            cols = columns(_apply(center, selector))
            updated = []
            for group in pieces:
                image = tuple(_apply(cols, x) for x in group)
                for part in (basis(image), basis(x^y for x, y in zip(group, image))):
                    if part:
                        updated.append(part)
            pieces = updated
        assert len(pieces) == len(projections)
        stats['hidden splits'] += len(pieces)-1
        result.extend(tuple(_apply(bits, x) for x in group) for group in pieces)
    assert len(basis(v for group in result for v in group)) == live.bit_count()
    return result


def _values(p, points):
    """Evaluate a polynomial on a batch of vectors with bit-parallel XOR."""
    points = tuple(dict.fromkeys(points))
    columns = {}
    for j, v in enumerate(points):
        for bit in bitlist(v):
            columns[bit] = columns.get(bit, 0) | (1 << j)
    answers = 0
    for m in p:
        term = (1 << len(points))-1 if not m else -1
        for bit in bitlist(m):
            term &= columns.get(bit, 0)
            if not term:
                break
        answers ^= term
    return {v: (answers >> j) & 1 for j, v in enumerate(points)}


def _ports(group, signatures):
    """Change local coordinates so only the first r columns couple outside."""
    pivots, internal = {}, []
    for v, row in zip(group, signatures):
        while row:
            x = row & -row
            if x not in pivots:
                pivots[x] = row, v
                break
            other, prev = pivots[x]
            row ^= other
            v ^= prev
        else:
            internal.append(v)
    return tuple(v for _, v in pivots.values())+tuple(internal), len(pivots)


def _interfaces(p, groups):
    # p has no constant. Cross differences are bilinear between summands.
    def cross(a, b):
        return val[a ^ b] ^ val[a] ^ val[b]
    def samples(groups):
        vectors = [v for group in groups for v in group]
        return _values(p, vectors+[a ^ b for a, b in combinations(vectors, 2)])
    val = samples(groups)
    blocks, ranks = [], []
    for i, group in enumerate(groups):
        outside = [v for j, g in enumerate(groups) if j != i for v in g]
        rows = [sum(cross(v, u) << j for j, u in enumerate(outside)) for v in group]
        block, rank = _ports(group, rows)
        blocks.append(block)
        ranks.append(rank)
    val = samples([g[:r] for g, r in zip(blocks, ranks)])
    links = {}
    for i, group in enumerate(blocks):
        for j in range(i):
            matrix = tuple(sum(cross(v, u) << k
                               for k, u in enumerate(blocks[j][:ranks[j]]))
                           for v in group[:ranks[i]])
            if any(matrix):
                links[i, j] = matrix
    return blocks, ranks, links


def _local(p, group):
    """Interpolate the local degree <= 3 polynomial on weights 1, 2, 3."""
    masks = [sum(1 << j for j in choice) for d in (1, 2, 3)
             for choice in combinations(range(len(group)), d)]
    terms = set()
    values = {0: 0}
    for start in range(0, len(masks), 1024):
        batch = masks[start:start+1024]
        vectors = [_apply(group, m) for m in batch]
        raw = _values(p, vectors)
        for m, v in zip(batch, vectors):
            values[m] = raw[v]
            sub, bit = m, 0
            while sub:
                bit ^= values[sub]
                sub = (sub-1) & m
            if bit:
                terms.add(m)
    return frozenset(terms)


def _order(ranks, links):
    graph = {i: set() for i in range(len(ranks))}
    for i, j in links:
        graph[i].add(j)
        graph[j].add(i)
    order = []
    while graph:
        i = min(graph, key=lambda x: (len(graph[x]), sum(ranks[j] for j in graph[x]), x))
        bag = graph.pop(i)
        order.append((i, tuple(sorted(bag)), ranks[i]+sum(ranks[j] for j in bag)))
        for j in bag:
            graph[j].update(bag-{j})
            graph[j].discard(i)
    return order


def _phase_on(p, fixed, value):
    out = set()
    for term in p:
        if term & fixed & ~value:
            continue
        out.symmetric_difference_update([term & ~fixed])
    return frozenset(out)


def _assignments(scope, ranks):
    return product(*(range(1 << ranks[i]) for i in scope))


def _contract(tables, ranks, links, order):
    factors = [((i,), {(x,): a for x, a in enumerate(table)})
               for i, table in enumerate(tables)]
    for (i, j), matrix in links.items():
        factors.append(((i, j), {(x, y): (-1)**((_apply(matrix, x) & y).bit_count() & 1)
                                 for x, y in _assignments((i, j), ranks)}))
    for i, neighbors, _ in order:
        bucket = [entry for entry in factors if i in entry[0]]
        factors = [entry for entry in factors if i not in entry[0]]
        out = {}
        for values in _assignments(neighbors, ranks):
            point = dict(zip(neighbors, values))
            total = 0
            for point[i] in range(1 << ranks[i]):
                total += prod(table[tuple(point[j] for j in scope)] for scope, table in bucket)
            out[values] = total
        factors.append((neighbors, out))
    return prod(table[()] for scope, table in factors)


class Compiler:
    """One global budget for searches, reductions, branches and table entries."""
    def __init__(self, budget=100000, width=12, dimension=96, parity_depth=3,
                 parity_probes=256):
        for bound in (budget, width, dimension, parity_depth, parity_probes):
            if type(bound) is not int or bound < 0:
                raise ValueError('expected nonnegative integer limits')
        self.budget = budget
        self.width = width
        self.dimension = dimension
        self.parity_depth = parity_depth
        self.parity_probes = parity_probes
        self.stats = Counter()

    def charge(self, kind, n=1):
        if self.stats['work']+n > self.budget:
            raise Unsupported('global work cap')
        self.stats['work'] += n
        self.stats[kind] += n

    def _table(self, p, n, r):
        full = (1 << n)-1
        fixed = (1 << r)-1
        free = full ^ fixed
        forms = None
        if n-r > 2:
            # All boundary values have the same remaining cubic part.
            cubic = frozenset(m for m in _triples(p) if not m & fixed)
            if not cubic:
                forms = ()
            else:
                shared = shared_parity(cubic)
                if shared:
                    forms = (shared,)
                elif n > self.width and self.parity_depth > 1:
                    self.charge('search attempts')
                    report = find_parities(cubic, min(self.parity_depth, n-r-1),
                                           probes=min(self.parity_probes,
                                                      self.budget-self.stats['work']))
                    self.charge('parity probes', report.stats.get('probes', 0))
                    if report.forms is None:
                        self.stats['unsuccessful searches'] += 1
                    forms = report.forms
        if forms is not None:
            self.charge('local quadratic sums', 1 << (r+len(forms)))
            self.stats['parity tables' if forms else 'quadratic tables'] += 1
            return [sliced_sum(free, _phase_on(p, fixed, x), forms) for x in range(1 << r)]
        if n > self.width:
            return None
        self.charge('local assignments', 1 << n)
        table = [0]*(1 << r)
        for x in range(1 << n):
            table[x & fixed] += (-1)**sum(m & x == m for m in p)
        return table

    def _lift(self, live, p, blocks, ranks):
        # A wide boundary can become small after conditioning a shared
        # parity inside one summand. Lift the parity to the original basis.
        for i in sorted(range(len(blocks)), key=lambda j: -ranks[j]):
            group = blocks[i]
            local = shared_parity(_triples(_local(p, group)))
            if local:
                columns = [v for block in blocks for v in block]
                rhs = sum(len(block) for block in blocks[:i])
                mark = 1 << live.bit_length()
                rows = [v | (mark if (local << rhs) >> j & 1 else 0)
                        for j, v in enumerate(columns)]
                cut = next(x ^ mark for x in binary_kernel(rows, live | mark) if x & mark)
                self.stats['lifted cuts'] += 1
                return cut
        return None

    def _split(self, live, p, cut):
        self.charge('splits')
        return sum(self.count(v, f) for v, f in _slices(live, p, cut))

    def count(self, live, p):
        self.charge('calls')
        scale = 1
        while True:
            if 0 in p:
                p = p-{0}
                scale = -scale
            used = cubic = 0
            for m in p:
                used |= m
                if m.bit_count() == 3:
                    cubic |= m
            scale <<= (live ^ used).bit_count()
            live = used
            if not cubic:
                self.charge('quadratic leaves')
                return scale*quadratic_sum(live, p)
            if live != cubic:
                self.charge('axis pairs')
                degree = Counter(x for m in p for x in bitlist(m))
                factor, p, removed = _axis_pair(p, live ^ cubic, degree)
                if not factor:
                    return 0
                live ^= removed
                scale *= factor
                continue
            self.charge('direction tests')
            step = coordinate_reduce(p, live)
            if step is None:
                break
            factor, p, live = step
            if not factor:
                return 0
            scale *= factor

        triples = _triples(p)
        shared = shared_parity(triples)
        if shared:
            self.charge('shared parity sums', 2)
            return scale*sliced_sum(live, p, (shared,))
        if live.bit_count() > self.dimension:
            raise Unsupported('linear system dimension cap')
        self.charge('decompositions')
        groups = split_tensor(live, triples, self.stats)
        blocks, ranks, links = _interfaces(p, groups)
        order = _order(ranks, links)
        peak = max(w for _, _, w in order)
        self.stats['peak bag'] = max(self.stats['peak bag'], peak)
        self.stats['blocks'] += len(blocks)
        self.stats['links'] += len(links)
        edges = sum(1 << (ranks[i]+ranks[j]) for i, j in links)
        bags = sum(1 << w for _, _, w in order)
        remaining = self.budget-self.stats['work']
        # When a contraction is expensive, give a local parity cut at most
        # half its projected work. A failed attempt stays on the ledger.
        eligible = peak <= self.width and edges+bags <= remaining
        considered = eligible and max(ranks) >= 3 and edges+bags > 8*live.bit_count()
        cut = self._lift(live, p, blocks, ranks) if considered else None
        if cut is not None:
            reserve = edges+bags+sum(1 << len(g) for g in blocks)
            allowance = min((edges+bags)//2, max(0, remaining-reserve)
                            if reserve <= remaining else remaining//2)
            if allowance:
                old = self.budget
                self.budget = self.stats['work']+allowance
                self.stats['trial splits'] += 1
                try:
                    return scale*self._split(live, p, cut)
                except Unsupported:
                    self.stats['abandoned trials'] += 1
                finally:
                    self.budget = old
        if eligible:
            tables = []
            for g, rank in zip(blocks, ranks):
                table = self._table(_local(p, g), len(g), rank)
                if table is None:
                    self.stats['abandoned tables'] += len(tables)
                    break
                tables.append(table)
            else:
                self.stats['peak contracted'] = max(self.stats['peak contracted'], peak)
                self.charge('edge entries', edges)
                self.charge('bag assignments', bags)
                return scale*_contract(tables, ranks, links, order)

        if cut is None and not considered:
            cut = self._lift(live, p, blocks, ranks)
        if cut is not None:
            return scale*self._split(live, p, cut)
        degree = Counter(x for m in triples for x in bitlist(m))
        return scale*self._split(live, p, max(degree, key=lambda x: (degree[x], -x)))


def _evaluate(plan, engine, preview):
    if plan.impossible:
        return F(0), 'inconsistent'
    if preview and plan.evaluations <= 1:
        engine.charge('direct sums')
        return plan.sign(), 'direct'
    live, p = combine(plan)
    den = 1 << (plan.hadamards+len(plan.checks))
    cap = min(preview, engine.budget//8)
    if cap:
        counters = Counter()
        try:
            tree = _adaptive(live, p, counters, cap)
        except (Unsupported, RecursionError):
            tree = None
        engine.charge('preview calls', counters['calls'])
        engine.stats['preview pairings'] += counters['axis pairs']+counters['pairings']
        if tree is not None and tree.price <= engine.budget-engine.stats['work']:
            engine.charge('preview sums', tree.price)
            return F(tree.value(), den), 'adaptive'
        engine.stats['preview declined'] += 1
    return F(engine.count(live, p), den), 'blocks'


def solve(circuit, output=0, *, variables=2048, preview=8, **limits):
    """Use preview=0 to send every consistent declaration to the block pass."""
    if type(preview) is not int or preview < 0:
        raise ValueError('expected nonnegative preview limit')
    engine = Compiler(**limits)
    gates = normalize(circuit, output, 0)
    try:
        try:
            plan = forecast(gates, output, variables=variables)
        except Unsupported:
            engine.charge('nested attempts')
            program = nested(gates, output, nodes=engine.budget)
            engine.charge('nested nodes', program.nodes)
            sign, method = program.sign(), 'nested'
        else:
            sign, method = _evaluate(plan, engine, preview)
    except (Unsupported, RecursionError) as exc:
        return dict(label='UNRESOLVED', reason=str(exc), stats=dict(engine.stats))
    prob = (1-sign)/2
    assert 0 <= prob <= 1
    label = 'YES' if prob >= F(2, 3) else 'NO' if prob <= F(1, 3) else 'GAP'
    return dict(label=label, probability=prob, stats=dict(engine.stats), method=method)
