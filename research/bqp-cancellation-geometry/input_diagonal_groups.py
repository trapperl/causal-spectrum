"""Price signed Pauli histories on the affine support of the input-diagonal terms."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache, reduce
from math import prod
from operator import or_

from bqp_experiment_v5 import BudgetExceeded, binary_kernel, bitlist, cone, normalize, parity, phase_gates, signed_components
from bqp_modular_experiment import elimination_order
from cancellation_geometry_v8 import subassignments
from cancellation_geometry_v9 import mul
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v51 import apply
from cancellation_geometry_v69 import Certificate
from quadratic_sector import pull

# An affine form is an integer: the low bit is its offset, the others its linear mask.
def polynomial(form):
    return set(bitlist(form >> 1)) | ({0} if form & 1 else set())


def transfer(code):
    a,t = code & 7, code >> 3
    # Twice the Walsh coefficient. The common denominator is 2 per CCZ.
    if a == 0:
        return 2 if t == 0 else 0
    if t == 0:
        return 1
    if parity(a & t):
        return 0
    return 1 if parity(t) else -1


def compile_observable(circuit, output):
    x,z = {}, {output:1}
    phase, gates = set(), []
    for name,*qs in reversed(phase_gates(cone(normalize(circuit,output,0),output))):
        shifts = tuple(x.get(q,0) for q in qs)
        if name == 'H':
            q, = qs
            old_z = z.get(q,0)
            phase ^= mul(polynomial(shifts[0]),polynomial(old_z))
            x[q],z[q] = old_z,shifts[0]
        elif name == 'CCZ':
            new = tuple(2 << (3*len(gates)+i) for i in range(3))
            gates.append(shifts+new)
            for q,v in zip(qs,new):
                z[q] = z.get(q,0) ^ v
        elif name == 'CZ':
            a,b = qs
            u,v = shifts
            phase ^= mul(polynomial(u),polynomial(v))
            z[a],z[b] = z.get(a,0)^v,z.get(b,0)^u
        else:
            assert name == 'Z'
            phase ^= polynomial(shifts[0])
    return gates,phase,x,z


def compile_history(circuit, output):
    gates,phase,x,_ = compile_observable(circuit,output)
    return gates,phase,tuple(x.values())


def coordinates(forms):
    """Independent linear forms and the original affine forms expressed in them."""
    pivots, axes, projected = {}, [], []
    for form in forms:
        linear, label = form >> 1, 0
        while linear:
            i = linear.bit_length()
            if i not in pivots:
                new = 1 << len(axes)
                axes.append(form >> 1)
                pivots[i] = linear, label ^ new
                label = new
                break
            row, index = pivots[i]
            linear ^= row
            label ^= index
        projected.append((label << 1) | (form & 1))
    return tuple(axes),tuple(projected)


def value_of(form, assignment):
    return (form & 1) ^ parity((form >> 1) & assignment)


def chart_form(form, origin, directions):
    mask = form >> 1
    return value_of(form,origin) | sum((parity(mask & v) << (i+1)) for i,v in enumerate(directions))


@lru_cache(maxsize=8192)
def local_table(local):
    k = max(local).bit_length()-1 if max(local) else 0
    return tuple(transfer(sum(value_of(f,y) << i for i,f in enumerate(local))) for y in range(1 << k))


def project(gate, origin, directions):
    axes, local = coordinates([chart_form(f,origin,directions) for f in gate])
    return axes, local_table(local)


def anf(values):
    coeff = list(values)
    bit = 1
    while bit < len(coeff):
        for i in range(len(coeff)):
            if i & bit:
                coeff[i] ^= coeff[i ^ bit]
        bit <<= 1
    return {i for i,c in enumerate(coeff) if c}


def compose(poly,axes):
    return pull(poly,{1 << i:set(bitlist(v)) for i,v in enumerate(axes)})


def simplify(gates, phase, origin, directions):
    """Return affine consequences or the signed quadratic and remaining factors."""
    equations, residuals = [], []
    scale = 1
    substitutions = {1 << i:polynomial(chart_form(2 << i,origin,directions))
                     for i in range(3*len(gates))}
    sign = pull(phase,substitutions)
    for gate in gates:
        axes, row = project(gate,origin,directions)
        support = [i for i,v in enumerate(row) if v]
        if not support:
            return [(0,1)],None
        if len(support) < len(row):
            base = support[0]
            normals = binary_kernel((x^base for x in support),len(row)-1)
            equations.extend((apply(axes,n),parity(n & base)) for n in normals)
        # Pull all constant, linear and quadratic sign terms outside the table.
        low = {m for m in anf(v < 0 for v in row) if m.bit_count() <= 2}
        sign ^= compose(low,axes)
        weights = tuple(v*(-1)**(sum((m&i)==m for m in low)%2) for i,v in enumerate(row))
        if len(set(weights)) == 1:
            scale *= weights[0]
            continue
        periods = [u for u in range(len(row)) if all(weights[x]==weights[x^u] for x in range(len(row)))]
        keep = tuple(binary_kernel(periods,len(row)-1))
        compressed = [None]*(1 << len(keep))
        for i,w in enumerate(weights):
            index = sum(parity(m&i) << j for j,m in enumerate(keep))
            compressed[index] = w
        residuals.append((tuple(apply(axes,m) for m in keep),tuple(compressed)))
    return equations,(sign,scale,residuals)


def signed_equations(sign, forms, width):
    """Cancel opposite pairs within a fiber of the remaining weight tables."""
    free = tuple(binary_kernel(forms,(1 << width)-1))
    linear = []
    for v in free:
        d = derivative(sign,v)
        linear.append(sum(d-{0}))
    polar = [sum(parity(r & v) << i for i,r in enumerate(linear)) for v in free]
    equations = []
    for mask in binary_kernel(polar,(1 << len(free))-1):
        direction = apply(free,mask)
        d = derivative(sign,direction)
        if d:
            equations.append((sum(d-{0}),int(0 in d)))
    return equations


@dataclass
class Result:
    probability: Fraction | None
    rounds: int
    rank: int  # maximum residual parity rank visited before completion or abstention
    sums: int
    input_rank: int


def bucket_gap(local, factors, block, budget):
    """Bounded signed elimination on the actual free-input coordinates."""
    scopes = {m for m in local if m} | {sum_mask(axes) for axes,_ in factors}
    limit = budget.bit_length()-1
    if any(s.bit_count() > limit for s in scopes):
        return None
    try:
        order,_ = elimination_order(scopes,block,limit)
    except BudgetExceeded:
        return None
    rows = [(m,{x:(-1 if x == m else 1) for x in subassignments(m)}) for m in local if m]
    for axes,weights in factors:
        mask = sum_mask(axes)
        rows.append((mask,{x:weights[sum(parity(x&a) << i for i,a in enumerate(axes))]
                           for x in subassignments(mask)}))
    scalar = 1
    for bit in order:
        hits = [(s,w) for s,w in rows if s & bit]
        rows = [(s,w) for s,w in rows if not s & bit]
        boundary = reduce(or_,(s for s,_ in hits),bit)^bit
        table = {}
        for x in subassignments(boundary):
            table[x] = sum(prod(w[s & (x|v)] for s,w in hits) for v in (0,bit))
        if boundary:
            rows.append((boundary,table))
        else:
            scalar *= table[0]
    return scalar


def contract(sign, tables, width, budget):
    scopes = list(sign)+[sum_mask(axes) for axes,_ in tables]
    bits = (1 << width)-1
    parts = signed_components(set(scopes).union(bitlist(bits)),bits)
    answer = -1 if 0 in sign else 1
    work = peak = 0
    for block in sorted(parts):
        local = {m for m in sign if m & block}
        factors = [(a,row) for a,row in tables if sum_mask(a) & block]
        axes, projections = coordinates([v << 1 for a,_ in factors for v in a])
        peak = max(peak,len(axes))
        if 1 << len(axes) > budget:
            subtotal = bucket_gap(local,factors,block,budget)
            if subtotal is None:
                return None,peak,work
            answer *= subtotal
            if not answer:
                break
            continue
        block_bits = tuple(bitlist(block))
        dense = {b:1 << i for i,b in enumerate(block_bits)}
        local = pull(local,{b:{v} for b,v in dense.items()})
        rows = [sum(dense[b] for b in bitlist(v)) for v in axes]
        total = 0
        for y in range(1 << len(axes)):
            weight, pos = 1,0
            for a,table in factors:
                index = sum(value_of(projections[pos+i],y) << i for i in range(len(a)))
                weight *= table[index]
                pos += len(a)
            if weight:
                eq = [(r,(y >> i)&1) for i,r in enumerate(rows)]
                off,dirs,_ = affine_space(eq,len(block_bits))
                replacements = {1 << i:polynomial(chart_form(2 << i,off,dirs)) for i in range(len(block_bits))}
                total += weight*quadratic_gap(pull(local,replacements),(1 << len(dirs))-1)
                work += 1
        answer *= total
        if not answer:
            break
    return answer,peak,work


def sum_mask(axes):
    return reduce(or_,axes,0)


def analyze(circuit,output,budget=64):
    if type(budget) is not int or budget < 1:
        raise ValueError('positive fiber budget required')
    gates,phase,terminal = compile_history(circuit,output)
    gap,rounds,rank,count,input_rank = history_sum(gates,phase,terminal,budget)
    probability = None if gap is None else (1-gap)/2
    return Result(probability,rounds,rank,count,input_rank)


def history_sum(gates,phase,terminal,budget):
    """Signed expectation numerator with its CCZ normalization, on an affine endpoint."""
    width = 3*len(gates)
    eq = [(f >> 1,f & 1) for f in terminal]
    solution = affine_space(eq,width)
    input_rank = width-len(solution[1]) if solution else width
    rounds = 0
    while solution is not None:
        origin, directions, reduced = solution
        # RREF uses highest pivots, and affine_space's parameters are its free physical bits.
        free_bits = tuple(bitlist(((1 << width)-1) ^ sum(1 << (r.bit_length()-1) for r,_ in reduced)))
        equations, data = simplify(gates,phase,origin,directions)
        if not equations:
            sign,scale,tables = data
            if tables:
                equations = signed_equations(sign,[v for a,_ in tables for v in a],len(directions))
        if not equations:
            gap,rank,count = contract(sign,tables,len(directions),budget)
            value = None if gap is None else Fraction(scale*gap,1 << len(gates))
            return value,rounds,rank,count,input_rank
        rounds += 1
        eq = reduced+[(apply(free_bits,mask),rhs) for mask,rhs in equations]
        solution = affine_space(eq,width)
    return Fraction(0),rounds,0,0,input_rank


def certificate(circuit,output,budget):
    result = analyze(circuit,output,budget)
    if result.probability is None:
        return None
    return Certificate('input-diagonal signed history sum',result.probability,result.probability)
