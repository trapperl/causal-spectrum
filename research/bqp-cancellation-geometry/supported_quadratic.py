"""Fit and evaluate a quadratic on populated disagreements of two aligned branches."""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations

from aligned_branch_decision import alignment
from bqp_experiment_v5 import bitlist, signed_components
from cancellation_geometry_v9 import mul, value
from cancellation_geometry_v16 import derivative
from cancellation_geometry_v17 import compact
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v44 import phase_blocks, walsh
from cancellation_geometry_v45 import predicate
from cancellation_geometry_v51 import apply, center_blocks, rewrite
from cancellation_geometry_v60 import readout_branches
from cancellation_geometry_v61 import check_phase
from cancellation_geometry_v69 import Certificate


@dataclass(frozen=True)
class Result(Certificate):
    widths: tuple = ()
    means: tuple = ()


def local_model(phase, mask):
    """Walsh masses and a monomial basis of functions on their positive support."""
    axes = tuple(bitlist(mask))
    size = 1 << len(axes)
    local = compact({m for m in phase if m and not m & ~mask}, mask)
    amps = walsh([1-2*value(local,x) for x in range(size)])
    masses = [a*a for a in amps]
    support = [w for w, mass in enumerate(masses) if mass]
    pivots, normal = {}, {}
    for m in sorted(range(size), key=lambda m:(m.bit_count(),m)):
        column = sum(1 << j for j,w in enumerate(support) if (w&m)==m)
        used = 0
        while column:
            pivot = column.bit_length()-1
            if pivot not in pivots:
                pivots[pivot] = column, used ^ (1 << m)
                used = 1 << m
                break
            row, coeffs = pivots[pivot]
            column ^= row
            used ^= coeffs
        normal[apply(axes,m)] = tuple(apply(axes,b.bit_length()-1) for b in bitlist(used))
    return masses, normal


def fit_on_support(weight, delta, masks, models):
    """Solve (weight + Q) delta = 0 on the product support with block-additive Q."""
    candidates = [0]
    for mask in masks:
        axes = tuple(bitlist(mask))
        candidates.extend(axes)
        candidates.extend(i|j for i,j in combinations(axes,2))

    cache = {}
    def normal_form(poly):
        out = set()
        for term in poly:
            if term not in cache:
                factors = {0}
                for mask, (_, normal) in zip(masks,models):
                    local = term & mask
                    if local:
                        factors = {a|b for a in factors for b in normal[local]}
                cache[term] = factors
            out.symmetric_difference_update(cache[term])
        return out

    rows = {}
    for index,m in enumerate(candidates):
        for term in normal_form(mul({m},delta)):
            rows[term] = rows.get(term,0) | (1 << index)
    rhs = normal_form(mul(weight,delta))
    equations = [(rows.get(m,0),int(m in rhs)) for m in rows.keys() | rhs]
    sol = affine_space(equations,len(candidates))
    if sol is None:
        raise Unsupported('no block-additive quadratic on populated disagreements')
    q = {m for i,m in enumerate(candidates) if sol[0] >> i & 1}
    assert not normal_form(mul(weight ^ q,delta))
    return q


def weighted_sign(weight, masks, models):
    total = Fraction(-1 if 0 in weight else 1)
    for mask,(masses,_) in zip(masks,models):
        local = compact({m for m in weight if m and not m & ~mask},mask)
        total *= Fraction(sum(v*(1-2*value(local,i)) for i,v in enumerate(masses)),sum(masses))
    return total


def evaluate(phase, weight, delta, masks, cap, flip):
    widths = tuple(m.bit_count() for m in masks)
    if max(widths,default=0) > cap:
        raise Unsupported('block width exceeds budget')
    models = [local_model(phase,m) for m in masks]
    q = fit_on_support(weight,delta,masks,models)
    u,v = (weighted_sign(p,masks,models) for p in (q,q ^ delta))
    probability = Fraction(1,2) - (u-v)/4
    assert 0 <= probability <= 1
    if flip:
        probability = 1-probability
    return Result('quadratic on populated disagreements',probability,probability,
                  widths=widths,means=(u,v))


def solve_phases(first, second, n, shift, offset=False, max_width=None):
    if n < 1 or not 0 <= shift < 1 << n:
        raise ValueError('invalid data width or shift')
    cap = max(6,n.bit_length()) if max_width is None else max_width
    if cap < 0:
        raise ValueError('negative width cap')
    check_phase(first,n,3)
    check_phase(second,n,4)
    if shift == 0:
        return Result('constant readout',Fraction(int(offset)),Fraction(int(offset)))
    h,(left,right) = readout_branches(first,second,n,shift)
    N = n-1
    witness = alignment(left,right,N)
    if witness is None:
        raise Unsupported('branches do not align by translation')
    delta = derivative(h,witness[1])
    if not delta:
        return Result('no disagreements',Fraction(1,2),Fraction(1,2))
    live = (1<<N)-1
    masks = sorted(signed_components(set(bitlist(live)) | left | delta,live))
    try:
        return evaluate(left,h,delta,masks,cap,offset)
    except Unsupported:
        pass

    blocks,_ = center_blocks(left,N)
    columns = [v for block in blocks for v in block]
    # If x=Bz, the recovered frequency coordinates are B^T w.
    dual = [affine_space([(v,int(i==j)) for i,v in enumerate(columns)],N)[0]
            for j in range(N)]
    phase = rewrite(left,columns)
    h,delta = rewrite(h,dual), rewrite(delta,dual)
    pieces = set()
    start = 0
    for block in blocks:
        pieces.add(((1 << len(block))-1) << start)
        start += len(block)
    masks = sorted(signed_components(pieces | phase | delta,live))
    return evaluate(phase,h,delta,masks,cap,offset)


def solve(circuit, output, max_width=None):
    for data,prefix,m1,middle,m2,shift,offset in phase_blocks(circuit,output):
        try:
            n = len(data)
            first = predicate(data,prefix[n:],m1)
            second = predicate(data,middle,m2)
            s = sum(1<<i for i,w in enumerate(data) if w in shift)
            return solve_phases(first,second,n,s,offset,max_width)
        except Unsupported:
            continue
    raise Unsupported('no supported two-phase layout and block fit within budget')
