"""Exact signed path summation by interchangeable site labels."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod

from bqp_experiment_v5 import bitlist
from cancellation_geometry_v69 import Certificate
from paired_disagreements import compile_paths
from visible_wire_sums import certificate as visible_wire_certificate

LABELS = range(4)
UNIT = ((1, 1, 1, 1),)*4


def transpose(table):
    return tuple(zip(*table))


@dataclass
class Factors:
    weights: dict
    edges: dict
    scalar: int

    def edge(self, i, j):
        if i < j:
            return self.edges.get((i,j), UNIT)
        return transpose(self.edges.get((j,i), UNIT))

    def eliminate(self):
        """Sum a degree-zero, one or two site, retaining at most a pair factor."""
        while True:
            neighbors = {i:[] for i in self.weights}
            for i,j in self.edges:
                neighbors[i].append(j)
                neighbors[j].append(i)
            site = next((i for i,adj in neighbors.items() if len(adj) <= 2), None)
            if site is None:
                return
            adj = sorted(neighbors[site])
            weight = self.weights.pop(site)
            tables = [self.edge(site,j) for j in adj]
            for j in adj:
                del self.edges[tuple(sorted((site,j)))]
            if not adj:
                self.scalar *= sum(weight)
            elif len(adj) == 1:
                j, = adj
                self.weights[j] = tuple(self.weights[j][a]*sum(weight[x]*tables[0][x][a] for x in LABELS)
                                        for a in LABELS)
            else:
                j,k = adj
                old = self.edge(j,k)
                joined = tuple(tuple(old[a][b]*sum(weight[x]*tables[0][x][a]*tables[1][x][b]
                                                    for x in LABELS) for b in LABELS) for a in LABELS)
                if joined == UNIT:
                    self.edges.pop((j,k), None)
                else:
                    self.edges[j,k] = joined

    def interchangeable(self, i, j):
        return (self.weights[i] == self.weights[j] and self.edge(i,j) == self.edge(j,i)
                and all(self.edge(i,k) == self.edge(j,k) for k in self.weights if k != i and k != j))

    def classes(self):
        classes = []
        for i in self.weights:
            for group in classes:
                if self.interchangeable(group[0], i):
                    group.append(i)
                    break
            else:
                classes.append([i])
        return classes


def local_factors(paths):
    if paths.variables != paths.differences or not paths.variables:
        return None
    wires = paths.internal_by_wire
    owner = {bit:q for q, bits in wires.items() for bit in bits}
    links = {q:set() for q in wires}
    for term in paths.phase:
        if term.bit_count() == 3:
            group = {owner[b] for b in bitlist(term)}
            for q in group:
                links[q].update(group)
    max_local_bits = max(64, paths.variables.bit_count()+1).bit_length()-1
    site_of = {}
    sites = []
    for q in wires:
        if q in site_of:
            continue
        stack = [q]
        bits = []
        while stack:
            wire = stack.pop()
            if wire in site_of:
                continue
            site_of[wire] = len(sites)
            bits.extend(wires[wire])
            if len(bits) > max_local_bits:
                return None
            stack.extend(links[wire])
        sites.append(sorted(bits))

    local = [[] for _ in sites]
    ports = [set() for _ in sites]
    crossing = {}
    for term in paths.phase - {0}:
        bits = list(bitlist(term))
        groups = [site_of[owner[b]] for b in bits]
        if len(set(groups)) == 1:
            local[groups[0]].append(term)
            continue
        # A cubic's wires have already been joined into one site.
        (i,a),(j,b) = sorted(zip(groups,bits))
        ports[i].add(a)
        ports[j].add(b)
        crossing.setdefault((i,j), []).append((a,b))
    if any(len(p) > 2 for p in ports):
        return None
    indices = [{b:i for i,b in enumerate(sorted(p))} for p in ports]
    weights = {}
    for i, bits in enumerate(sites):
        row = [0]*4
        for choice in range(1 << len(bits)):
            ones = sum(b for k,b in enumerate(bits) if choice >> k & 1)
            label = sum(1 << k for b,k in indices[i].items() if ones & b)
            row[label] += (-1)**(sum(t & ones == t for t in local[i]) % 2)
        weights[i] = tuple(row)
    edges = {}
    for (i,j), terms in crossing.items():
        shifts = [(indices[i][a], indices[j][b]) for a,b in terms]
        edges[i,j] = tuple(tuple((-1)**(sum((x >> a) & (y >> b) & 1 for a,b in shifts) % 2)
                                 for y in LABELS) for x in LABELS)
    return Factors(weights, edges, -1 if 0 in paths.phase else 1)


def histograms(n):
    for a in range(n+1):
        for b in range(n-a+1):
            for c in range(n-a-b+1):
                counts = (a,b,c,n-a-b-c)
                yield counts, comb(n,a)*comb(n-a,b)*comb(n-a-b,c)


def signed_sum(model, groups):
    within = [(model.weights[g[0]], model.edge(g[0],g[1]) if len(g)>1 else UNIT) for g in groups]
    between = {(i,j):model.edge(groups[i][0],groups[j][0]) for i,j in combinations(range(len(groups)),2)}
    total = 0
    for assignment in product(*(histograms(len(g)) for g in groups)):
        term = model.scalar
        for i,(counts,ways) in enumerate(assignment):
            unary, pair = within[i]
            term *= ways
            for a,n in enumerate(counts):
                term *= unary[a]**n * pair[a][a]**comb(n,2)
                term *= prod(pair[a][b]**(n*counts[b]) for b in range(a))
        for (i,j), pair in between.items():
            term *= prod(pair[a][b]**(u*v) for a,u in enumerate(assignment[i][0])
                         for b,v in enumerate(assignment[j][0]))
        total += term
    return total


def certificate(circuit, output, histogram_budget):
    if type(histogram_budget) is not int or histogram_budget < 1:
        raise ValueError('require a positive histogram budget')
    paths = compile_paths(circuit, output)
    if paths.impossible:
        return None
    model = local_factors(paths)
    if model is None:
        return visible_wire_certificate(paths, histogram_budget)
    # A separate fallback for this representation uses the pre-elimination
    # triangle inequality. All original pair factors have absolute value one.
    mass_bound = prod(sum(map(abs,w)) for w in model.weights.values())
    denominator = 1 << paths.hadamards
    model.eliminate()
    groups = model.classes()
    count = prod(comb(len(g)+3,3) for g in groups)
    if count <= histogram_budget:
        signed = signed_sum(model, groups)
        lo = hi = Fraction(signed*signed, denominator)
        method = 'exact interchangeable site-label counts'
    else:
        lo, hi = Fraction(0), min(Fraction(1), Fraction(mass_bound**2, denominator))
        method = 'absolute local site-weight bound'
    if paths.complement:
        lo, hi = 1-hi, 1-lo
    result = Certificate(method, lo, hi)
    if result.label != 'UNRESOLVED':
        return result
    return visible_wire_certificate(paths, histogram_budget)
