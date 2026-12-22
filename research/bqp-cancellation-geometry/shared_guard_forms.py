"""Deterministic path readout with a logarithmic number of shared dense quadratic forms."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import binary_kernel, bitlist
from cancellation_geometry_v9 import value
from cancellation_geometry_v16 import quadratic_gap
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v51 import basis
from cancellation_geometry_v69 import Certificate
from multiple_zero_guards import cover_cell, prepare, readout_charts, subsets, switches
from pinned_quadratic import uniform_mean
from zero_guard_chain import matching_cover


@dataclass
class Split:
    residual: list
    forms: list
    codes: list

    def label(self, a):
        v = a & (a >> 1)
        answer = 0
        for p,code in enumerate(self.codes):
            if not (v >> p) & 1:
                answer ^= code
        return answer

    def polynomial(self, label):
        pairs = set()
        for bit in bitlist(label):
            pairs ^= self.forms[bit.bit_length()-1]
        return {(1 << i) | (1 << j) for i,j in pairs}


def split_rows(rows, cap, max_forms, noisy=False):
    """Greedy decoding. For noisy templates each chosen row contributes at most cap errors."""
    forms, codes, span, residual = [],[],[frozenset()], []
    for row in rows:
        quadratic = frozenset((i,j) for i,j in row if i!=j)
        loops = [(i,j) for i,j in row if i==j]
        radius = (len(forms)+1)*cap if noisy else cap
        for code, candidate in enumerate(span):
            if abs(len(quadratic)-len(candidate)) > radius:
                continue
            diff = quadratic ^ candidate
            if len(diff)<=radius:
                break
        else:
            if len(forms)>=max_forms:
                raise Unsupported("independent dense forms exceed the search budget")
            code = len(span)
            forms.append(quadratic)
            span += [s ^ quadratic for s in span]
            diff = frozenset()
        codes.append(code)
        residual.append(loops + sorted(diff))
    return Split(residual,forms,codes)


def polar(poly, mask):
    rows = {}
    for term in poly:
        if term.bit_count()==2 and not term & ~mask:
            x,y = bitlist(term)
            rows[x] = rows.get(x,0) ^ y
            rows[y] = rows.get(y,0) ^ x
    return basis(rows.values())


def spectrum(poly):
    """Nonzero normalized Walsh coefficients of a low-rank Boolean quadratic."""
    active = 0
    for term in poly:
        active |= term
    image = polar(poly,active)
    equations = [(d,value(poly,d)^int(0 in poly)) for d in binary_kernel(image,active)]
    # The free coordinates outside active can be zero; only the affine origin is needed.
    pos = list(bitlist(active))
    # Solve in compact coordinates so unused vertices do not generate a large null-space list.
    def compact(d):
        return sum(1 << j for j,axis in enumerate(pos) if d & axis)
    origin = affine_space([(compact(d),v) for d,v in equations],len(pos))[0]
    origin = sum(axis for j,axis in enumerate(pos) if (origin >> j) & 1)
    support = [origin]
    for row in image:
        support += [d ^ row for d in support]
    for d in support:
        gap = quadratic_gap(poly ^ set(bitlist(d)),active)
        yield d,Fraction(gap,1 << len(pos))


def path_cell(codes, label, shift):
    """Probability of the dense label and g(a)=g(a+shift), via a two-state path transfer."""
    states = {(0,0):1,(1,0):1}
    for p,code in enumerate(codes):
        new = defaultdict(int)
        for (a,word),weight in states.items():
            b = a ^ ((shift >> p) & 1)
            for nxt in (0,1):
                v = a & nxt
                if v == (b & (nxt ^ ((shift >> (p+1)) & 1))):
                    new[nxt, word if v else word ^ code] += weight
        states = new
    return Fraction(states.get((0,label),0)+states.get((1,label),0),1 << (len(codes)+1))


def separated_matching(poly, codes):
    """Return conditional sign mean if the distinct used frequencies are independent of the label."""
    m = len(codes)
    label_sites = {i for p,code in enumerate(codes) if code for i in (p,p+1)}
    used,neighbors_used = set(),set()
    result = Fraction(1)
    for term in poly:
        vertices = [bit.bit_length()-1 for bit in bitlist(term)]
        if len(vertices)!=2:
            return None
        probs = []
        for i in vertices:
            neighbors = {j for j in (i-1,i+1) if 0<=j<=m}
            if i in used or neighbors & (used | neighbors_used | label_sites):
                return None
            used.add(i)
            neighbors_used.update(neighbors)
            probs.append((1-Fraction(1,1 << len(neighbors)))/2)
        result *= 1-2*probs[0]*probs[1]
    return result


def low_rank_cell(split, label, poly, cover_axes, error_bits):
    h = len(split.forms)
    n = len(split.codes)+1
    c = len(cover_axes)
    cover = sum(1 << i for i in cover_axes)
    residual = split.residual
    pure = not any(residual)
    r = len(polar(poly,(1 << n)-1))
    total,err = Fraction(0),Fraction(0)
    for freq,coef in spectrum(poly):
        if pure:
            total += coef * path_cell(split.codes,label,freq)
            continue
        for lam in subsets(cover):
            def residual_sign(a,z):
                # The flip includes the static frequency; the cover character uses only lam.
                phase,miss = cover_cell(residual,cover,z,lam ^ freq,a)
                return phase ^ ((z & freq).bit_count()%2),miss
            def exact():
                signed = 0
                for a in range(1 << n):
                    if split.label(a)==label:
                        for z in subsets(cover):
                            phase,miss = residual_sign(a,z)
                            if not miss:
                                signed += 1-2*phase
                return Fraction(signed,1 << (n+c))
            def sign_at(point):
                mask = (1 << n)-1
                a,z = point & mask, (point >> n) & cover
                phase,miss = residual_sign(a,z)
                phase ^= ((miss & (point >> (2*n))).bit_count()%2)
                return phase ^ (((split.label(a)^label) & (point >> (3*n))).bit_count()%2)
            avg,budget = uniform_mean(3*n+h,7,error_bits+h+c+r,n+c,exact,sign_at)
            total += coef*avg
            err += abs(coef)*budget
    return total,err


def from_split(split, error_bits=3):
    m,h = len(split.codes),len(split.forms)
    n = m+1
    tol = Fraction(1,1 << (error_bits+h))
    edges = defaultdict(list)
    for p,row in enumerate(split.residual):
        for i,j in row:
            if i!=j:
                edges[i,j].append(p)
    matching,cover,_ = matching_cover(edges)
    switch_bound = Fraction(1)
    for event in switches(split.residual,edges,matching):
        switch_bound *= 1-Fraction(1,1 << (len(event.sites)+2))
    if switch_bound<=tol:
        err = (1 << h)*switch_bound
        return Certificate("bounded residual switches",(1-err)/2,(1+err)/2)
    # Use only complete disjoint path pairs, and remove cover coordinates from the polar matrix.
    live = ((1 << (n-n%2))-1) & ~sum(1 << i for i in cover)
    total,err = Fraction(0),Fraction(0)
    methods = set()
    for label in range(1 << h):
        poly = split.polynomial(label)
        if not any(split.residual):
            closed = separated_matching(poly,split.codes)
            if closed is not None:
                total += closed * path_cell(split.codes,label,0)
                methods.add("separated matching")
                continue
        rank = len(polar(poly,live))
        bound = Fraction(1023,1024)**rank
        # Charge the unnormalized cell contribution without dividing by its probability.
        if bound<=tol:
            err += bound
            methods.add("static rank bound")
            continue
        avg,budget = low_rank_cell(split,label,poly,cover,error_bits)
        total += avg
        err += budget
        methods.add("Walsh cell")
    return Certificate(" + ".join(sorted(methods)),max(Fraction(0),(1-total-err)/2),
                       min(Fraction(1),(1-total+err)/2))


def evaluate(rows, error_bits=3, cap=2, log_factor=1, hidden_forms=0, *, input_length=0):
    """Decoded input; a gate caller can include its original encoding length in the budget."""
    if cap<1 or error_bits<1 or min(log_factor,hidden_forms)<0 or not rows:
        raise ValueError("invalid cap, precision, log factor, or path")
    n = len(rows)+1
    rows = prepare(rows,n*(n+1)//2)
    if hidden_forms:
        try:
            split = split_rows(rows,cap,hidden_forms,noisy=True)
        except Unsupported:
            pass
        else:
            return from_split(split,error_bits)
    size = max(input_length, 1+n+sum(map(len,rows)))
    budget = log_factor*size.bit_length()
    return from_split(split_rows(rows,cap,budget),error_bits)


def solve(gates, output, error_bits=3, cap=2, log_factor=1, hidden_forms=0):
    if cap<1 or error_bits<1 or min(log_factor,hidden_forms)<0:
        raise ValueError("invalid budget")
    gates = list(gates)
    gate_length = sum(len(gate) for gate in gates)
    for data,prefix,m1,middle,m2,measured,flip in phase_blocks(gates,output):
        try:
            n = len(data)
            s = sum(1 << i for i,w in enumerate(data) if w in measured)
            first,second = predicate(data,prefix[n:],m1),predicate(data,middle,m2)
            for rows,offset in readout_charts(first,second,n,s,n*(n+1)//2):
                try:
                    ans = evaluate(rows,error_bits,cap,log_factor,hidden_forms,input_length=gate_length)
                except Unsupported:
                    continue
                if flip ^ offset:
                    return Certificate(ans.method,1-ans.upper,1-ans.lower)
                return ans
        except Unsupported:
            continue
    raise Unsupported("no verified shared-form layout within the budgets")
