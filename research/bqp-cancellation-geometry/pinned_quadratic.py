"""Certify a two-phase circuit by summing free frequencies on a private-output fiber."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from math import prod

from bqp_experiment_v5 import bitlist, toggle
from cancellation_geometry_v9 import mul, value
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate
from complementary_chain import affine_parts, evaluate_vector, irreducible, small_bias_point


def subsets(mask):
    a = mask
    while True:
        yield a
        if not a:
            break
        a = (a-1) & mask


def private_candidates(first, n, budget):
    """Choose one private leaf per monomial with eligible leaves."""
    incidence = {i: [] for i in bitlist((1 << n)-1)}
    for term in first:
        for i in bitlist(term):
            incidence[i].append(term)
    groups = {}
    for i,terms in incidence.items():
        if len(terms)==1 and terms[0].bit_count()>=2:
            groups.setdefault(terms[0],[]).append(i)
    if prod(map(len,groups.values())) > budget:
        raise Unsupported("private leaf choices exceed the discovery budget")
    for choices in product(*groups.values()):
        yield sum(choices)


@dataclass
class Plan:
    n: int
    S: int
    shift: int
    readout: set
    c: set
    g: dict
    guards: dict
    gradients: dict
    degree: int

    def pins(self, v):
        return sum(i for i,mask in self.guards.items() if mask & (v ^ self.shift))

    def residual(self, a, v, pins, y):
        u = y & pins
        b = pins | ((a ^ evaluate_vector(self.gradients, u|v)) & ~pins)
        sign = value(self.c,a) ^ value(self.c,b) ^ value(self.readout,u|v)
        sign ^= (((a ^ b) & u) ^ (b & self.shift)).bit_count() % 2
        mismatch = evaluate_vector(self.g,b) ^ v ^ (self.shift & ~self.S)
        return sign, mismatch

    def conditional(self, a, use_gauss=True):
        v = evaluate_vector(self.g,a)
        pins = self.pins(v)
        # Restrict private frequencies before testing whether b depends on y.
        q = set()
        for term in self.readout:
            if not term & ~self.S & ~v:
                toggle(q,term & self.S)
        if use_gauss and all(t.bit_count()<=2 for t in q) and not any(
                t & pins and t & ~pins for t in q):
            gradient = sum(t for t in q if t.bit_count()==1)
            b = pins | ((a ^ gradient) & ~pins)
            if evaluate_vector(self.g,b) != v ^ (self.shift & ~self.S):
                return Fraction(0)
            local = {t for t in q if not t & ~pins} ^ set(bitlist((a ^ b) & pins))
            sign = value(self.c,a) ^ value(self.c,b) ^ ((b & self.shift).bit_count()%2)
            return Fraction((-1)**sign * quadratic_gap(local,pins), 1 << pins.bit_count())
        total = 0
        for y in subsets(pins):
            sign, mismatch = self.residual(a,v,pins,y)
            if not mismatch:
                total += 1-2*sign
        return Fraction(total,1 << pins.bit_count())

    def exact(self):
        return sum((self.conditional(a) for a in subsets(self.S)),Fraction(0)) / (1 << self.S.bit_count())


def certify(first, readout, n, shift, private, guard_cap=2):
    if guard_cap < 1 or n < 1 or any(not 0<=mask<1<<n for mask in (shift,private)):
        raise ValueError("invalid width, guard cap or coordinate mask")
    check_phase(first,n,3)
    check_phase(readout,n,3)
    S = ((1 << n)-1) ^ private
    if any((m & private).bit_count()>1 for m in first):
        raise Unsupported("first phase is not affine on private wires")
    c,g = affine_parts(first,private)
    guards = {i:0 for i in bitlist(S)}
    for j,poly in sorted(g.items()):
        if len(poly)==1:
            for i in bitlist(next(iter(poly))):
                if guards[i].bit_count()<guard_cap:
                    guards[i] |= j
    # Each product is the indicator that all selected guards for i are off.
    free = {}
    for i,mask in guards.items():
        off = {0}
        for j in bitlist(mask):
            off = mul(off, {j} if shift & j else {0,j})
        free[i] = off
    mixed = {}
    for term in readout:
        for i,j in combinations(bitlist(term & S),2):
            mixed.setdefault((i,j),set()).add(term ^ i ^ j)
    for (i,j), delta in mixed.items():
        if mul(mul(free[i],free[j]),delta):
            raise Unsupported("a quadratic interaction survives on two free coordinates")
    gradients = {i:derivative(readout,i) for i in bitlist(S)}
    used = max((m.bit_count() for m in guards.values()),default=0)
    D = max(2,2*used+1)
    degree = 3*(2*used+2*D)
    return Plan(n,S,shift,readout,c,g,guards,gradients,degree)


def compile_phases(first, second, n, shift, guard_cap=2):
    check_phase(first,n,3)
    check_phase(second,n,4)
    if n < 1 or not 0 <= shift < 1 << n:
        raise ValueError("invalid data width or shift")
    r = derivative(second,shift)
    budget = (1+n+len(first)+len(r))**2
    for x in private_candidates(first,n,budget):
        try:
            return certify(first,r,n,shift,x,guard_cap)
        except Unsupported:
            continue
    raise Unsupported("no certified private-leaf partition")


def uniform_mean(length, degree, error_bits, exact_exponent, exact, sign_at):
    if error_bits < 1:
        raise ValueError("positive precision required")
    h = max(1,(length-1).bit_length())+(4+error_bits)*(1 << (degree-1))
    seed_bits = 2*degree*h
    if exact_exponent <= seed_bits:
        return exact(),Fraction(0)
    modulus = irreducible(h)
    mask = (1 << h)-1
    total = 0
    for seed in range(1 << seed_bits):
        point = 0
        for _ in range(degree):
            point ^= small_bias_point(seed & mask,(seed >> h) & mask,length,modulus)
            seed >>= 2*h
        total += 1-2*sign_at(point)
    return Fraction(total,1 << seed_bits),Fraction(1,1 << error_bits)


def estimate(plan, error_bits=3):
    # Draw a and t in disjoint positions of the first register; y uses the second.
    def sign_at(point):
        a = point & plan.S
        v = evaluate_vector(plan.g,a)
        sign, mismatch = plan.residual(a,v,plan.pins(v),point >> plan.n)
        return sign ^ ((point & mismatch).bit_count()%2)
    return uniform_mean(2*plan.n,plan.degree,error_bits,2*plan.S.bit_count(),plan.exact,sign_at)


def shared_graph(first, readout, shift):
    """Recognize bd plus cubic edge terms, with readout D plus those same terms."""
    if shift.bit_count()!=1:
        return None
    pairs = [t for t in first if t.bit_count()==2]
    if len(pairs)!=1 or not pairs[0] & shift:
        return None
    pair = pairs[0]
    triples = first - {pair}
    if not triples or any(t.bit_count()!=3 or t & pair for t in triples):
        return None
    if readout != triples | {pair ^ shift}:
        return None
    counts = {}
    for t in triples:
        for i in bitlist(t):
            counts[i] = counts.get(i,0)+1
    edges = set()
    for t in triples:
        leaf = next((i for i in bitlist(t) if counts[i]==1),None)
        if leaf is None or t ^ leaf in edges:
            return None
        edges.add(t ^ leaf)
    return edges


def graph_mean(edges, error_bits):
    adj = {}
    for edge in edges:
        i,j = bitlist(edge)
        adj.setdefault(i,set()).add(j)
        adj.setdefault(j,set()).add(i)
    unseen = set(adj)
    mean = Fraction(1)
    while unseen:
        root = min(unseen)
        order, parent, color = [root], {root:None}, {root:0}
        bipartite = True
        for i in order:
            for j in adj[i]:
                if j not in parent:
                    parent[j] = i
                    color[j] = 1-color[i]
                    order.append(j)
                elif color[j]==color[i]:
                    bipartite = False
        unseen.difference_update(order)
        n = len(order)
        size = sum(len(adj[i]) for i in order)//2
        if size == n-1:
            messages = {}
            for i in reversed(order):
                children = [j for j in adj[i] if parent[j]==i]
                zero = 3*prod(messages[j][0] for j in children)
                one = prod(messages[j][1] for j in children)
                messages[i] = zero+one,zero-one
            mean *= Fraction(messages[root][0],4**n)
        elif bipartite and size == sum(color.values())*(n-sum(color.values())):
            k = sum(color.values())
            mean *= 1-(1-Fraction(1,2**k))*(1-Fraction(1,2**(n-k)))/2
        else:
            # Treat the entire graph in one uniform expectation to avoid error growth.
            index = {v:1 << j for j,v in enumerate(adj)}
            compact = {sum(index[i] for i in bitlist(t)) for t in edges}
            count = len(index)
            def exact():
                total = sum((1-2*value(compact,w))*3**(count-w.bit_count())
                            for w in range(1 << count))
                return Fraction(total,4**count)
            def sign_at(point):
                return value(compact,point & (point >> count))
            return uniform_mean(2*count,4,error_bits,count,exact,sign_at)
    return mean,Fraction(0)


def solve(gates, output, error_bits=3, guard_cap=2):
    if error_bits < 1 or guard_cap < 1:
        raise ValueError("precision and guard cap must be positive")
    for data,prefix,m1,middle,m2,measured,flip in phase_blocks(gates,output):
        try:
            n = len(data)
            shift = sum(1 << i for i,w in enumerate(data) if w in measured)
            if not shift:
                return Certificate("constant output",Fraction(int(flip)),Fraction(int(flip)))
            first = predicate(data,prefix[n:],m1)
            second = predicate(data,middle,m2)
            check_phase(first,n,3)
            check_phase(second,n,4)
            edges = shared_graph(first,derivative(second,shift),shift)
            if edges is not None:
                mean,err = graph_mean(edges,error_bits)
                method = "shared cubic graph"
            else:
                plan = compile_phases(first,second,n,shift,guard_cap)
                mean,err = estimate(plan,error_bits)
                method = "quadratic sum on pinned coordinates"
        except Unsupported:
            continue
        p = (1+(mean if flip else -mean))/2
        return Certificate(method,max(0,p-err/2),min(1,p+err/2))
    raise Unsupported("no certified pinned-coordinate layout")
