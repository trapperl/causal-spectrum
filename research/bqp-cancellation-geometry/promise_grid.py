"""Promise certificates from output masks, bipartite patches and cut-rank damping."""
from collections import deque
from fractions import Fraction
from math import prod

from affine_branch_expansion import checked_budget, make_plan
from bqp_experiment_v5 import BudgetExceeded, bitlist
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v69 import Certificate
from correlated_rank import block_model, conditional_models
from joint_pattern import compile_joint, conjunction_cut, mask_weights
from residual_summaries import cut_ranks, input_groups, interaction_order, residual_sum


def orient(method, lo, hi, flip):
    if flip:
        lo, hi = 1-hi, 1-lo
    return Certificate(method, lo, hi)


def mask_certificate(circuit, output):
    prefix, factors, flip = conjunction_cut(circuit, output)
    # A wire whose only target write is H stays fair when used as a basis control.
    candidates = set(factors)
    fair = set()
    for gate in prefix:
        wire = gate[-1]
        if wire in candidates:
            if gate[0] == 'H' and wire not in fair:
                fair.add(wire)
            else:
                candidates.remove(wire)
                fair.discard(wire)
    if not fair:
        return None
    return orient('untouched fair conjunction factors', Fraction(0),
                  Fraction(1, 1 << len(fair)), flip)


def patch_interval(phase, probabilities):
    """Bound a quadratic parity by one induced bipartite neighborhood."""
    if any(term.bit_count() > 2 for term in phase):
        return None
    adjacency = {}
    for term in phase:
        if term.bit_count() == 2:
            x, y = bitlist(term)
            adjacency.setdefault(x, set()).add(y)
            adjacency.setdefault(y, set()).add(x)
    if not adjacency or any(p > Fraction(1,2) for p in probabilities.values()):
        return None
    root = min(adjacency, key=lambda x: (len(adjacency[x]), x))
    distance = {root:0}
    queue = deque([root])
    while queue:
        x = queue.popleft()
        if distance[x] == 4:
            continue
        for y in adjacency[x]:
            if y not in distance:
                distance[y] = distance[x]+1
                queue.append(y)
    left = {x for x,d in distance.items() if d%2}
    right = set(distance)-left
    if any((adjacency[x] & side) for side in (left,right) for x in side):
        return None
    if len(left) > len(right):
        left, right = right, left
    if len(left) > 6:
        return None
    left = sorted(left)
    columns = {y:sum(1 << j for j,x in enumerate(left) if x in adjacency[y]) for y in right}
    bias = Fraction(0)
    for assignment in range(1 << len(left)):
        mass = prod(probabilities[x] if assignment & (1 << j) else 1-probabilities[x]
                    for j,x in enumerate(left))
        bias += mass * prod(1-2*probabilities[y] for y,mask in columns.items()
                            if (mask & assignment).bit_count()%2)
    lower = (1-bias)/2
    pure = all(term.bit_count() != 1 for term in phase)
    if pure and len(distance) == len(adjacency):
        # No exterior edges and no linear offsets: the sign was integrated exactly.
        p = (1+bias)/2 if 0 in phase else lower
        return Certificate('exact local bipartite parity', p, p)
    return Certificate('induced bipartite parity bound', lower, 1-lower)


def bit_probabilities(groups):
    """Return the singleton marginals when rank damping applies."""
    probabilities = {}
    for group in groups:
        if group.axes.bit_count() != 1 or group.axes in probabilities:
            return None
        weights = dict(group.outcomes)
        if set(weights) != {0, group.axes} or any(w <= 0 for w in weights.values()):
            return None
        p = Fraction(weights[group.axes], sum(weights.values()))
        if not Fraction(1,4) <= p <= Fraction(3,4):
            return None
        probabilities[group.axes] = p
    return probabilities


def _parity_mean(phase, groups, tolerance, contraction=Fraction(15,16)):
    """Approximate or count exactly using the verified per-rank contraction factor."""
    order = groups
    rank = max(cut_ranks(phase, order), default=0)
    bound = contraction**rank
    if bound <= tolerance:
        return 0, bound
    # The first order is already provably small. An alternative cut may prove damping
    # or reduce exact work, without making the selected width any larger.
    if rank > 1:
        alternative = interaction_order(phase, groups)
        if alternative != groups:
            other_rank = max(cut_ranks(phase, alternative), default=0)
            other_bound = contraction**other_rank
            if other_bound <= tolerance:
                return 0, other_bound
            if other_rank < rank:
                order, rank = alternative, other_rank
    result = residual_sum(phase, order, 2 << rank)
    return Fraction(result.gap, result.mass), 0


def rank_interval(plan, groups, inverse_error):
    """Assumes each group is one independent bit with both masses at least 1/4."""
    if bit_probabilities(groups) is None or any(
            term.bit_count() > 2 for guard in plan.guards for term in guard):
        raise ValueError('rank damping requires quadratic guards on independent balanced singleton groups')
    return _rank_interval(plan.guards, plan.target, groups, inverse_error, Fraction(15,16))


def _rank_interval(guards, target, groups, inverse_error, contraction):
    masks, denominator, leakage = mask_weights(len(guards), 2*inverse_error)
    center = radius = Fraction(0)
    for mask, count in masks:
        phase = set()
        for bit in bitlist(mask):
            phase ^= guards[bit.bit_length()-1]
        mean, err = _parity_mean(phase, groups, Fraction(1,4*inverse_error), contraction) if mask else (1,0)
        sign = -1 if (mask & target).bit_count()%2 else 1
        center += count*sign*mean
        radius += count*err
    lo = max(Fraction(0), (center-radius)/denominator-leakage)
    hi = min(Fraction(1), (center+radius)/denominator)
    return lo, hi


def promise_certificate(circuit, output, inverse_error=4, branch_budget=None, *,
                        max_block_dimension=7, max_block_bias=Fraction(3,4)):
    budget = checked_budget(circuit, inverse_error, branch_budget)
    mask = mask_certificate(circuit, output)
    if mask is not None:
        return mask
    try:
        compiled = compile_joint(circuit, output)
        plan = make_plan(compiled)
    except Unsupported:
        return None
    try:
        groups = input_groups(plan, budget)
    except BudgetExceeded:
        groups = None
    probabilities = bit_probabilities(groups) if groups is not None else None
    if probabilities is None:
        model = (block_model(plan.guards, groups, max_block_dimension, max_block_bias)
                 if groups is not None else None)
        if model is not None:
            models = [model]
            method = 'cut rank on reachable correlated blocks'
        else:
            selected = conditional_models(plan, budget, max_block_dimension, max_block_bias)
            if selected is None:
                return None
            _, models = selected
            method = 'cut rank conditional on a shared fair seed'
        intervals = [_rank_interval(m.guards, plan.target, m.groups, inverse_error, m.contraction)
                     for m in models]
        lo = sum(a for a,_ in intervals)/len(models)
        hi = sum(b for _,b in intervals)/len(models)
        return orient(method, lo, hi, compiled.flip)
    if len(plan.guards) == 1:
        patch = patch_interval(plan.guards[0], probabilities)
        if patch is not None and patch.label != 'UNRESOLVED':
            return orient(patch.method, patch.lower, patch.upper,
                          compiled.flip ^ (plan.target == 0))
    lo, hi = rank_interval(plan, groups, inverse_error)
    return orient('cut-rank promise interval', lo, hi, compiled.flip)
