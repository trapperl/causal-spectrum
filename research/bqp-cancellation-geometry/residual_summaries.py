"""Discover and weight equal residual Boolean functions in a gate-derived order."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from operator import or_

from affine_branch_expansion import checked_budget, make_plan
from bqp_experiment_v5 import BudgetExceeded, bitlist, decision_polynomial, signed_components, toggle
from cancellation_geometry_v8 import subassignments
from cancellation_geometry_v9 import value
from cancellation_geometry_v44 import walsh
from cancellation_geometry_v51 import basis, apply
from cancellation_geometry_v69 import Certificate
from joint_pattern import LocalMoment, compile_joint, pattern_interval
from transported_charge import compact_gates


def restricted(phase, fixed, ones):
    reduced = set()
    zeros = fixed ^ ones
    for term in phase:
        if not term & zeros:
            toggle(reduced, term & ~fixed)
    return reduced


@dataclass
class Group:
    axes: int
    outcomes: tuple  # (set bits in this block, number of original choices)


def input_groups(plan, budget):
    visible = reduce(or_, (t for guard in plan.guards for t in guard), 0)
    supports = [reduce(or_, eq, 0) for eq in plan.equations]
    edges = set(supports).union(bitlist(visible))
    seed_mask = (1 << plan.seeds)-1
    parts = sorted(signed_components(edges, visible), key=lambda mask: mask & -mask)
    groups = []
    for part in parts:
        exposed = part & visible
        if not exposed:
            continue
        seeds = part & seed_mask
        definitions = [(1 << (plan.seeds+i), eq) for i, (eq, support) in
                       enumerate(zip(plan.equations, supports)) if support & part]
        h = len(definitions)
        t = exposed.bit_count()
        if 1 << min(seeds.bit_count(), h+t) > budget:
            raise BudgetExceeded('local input distribution exceeds budget')
        if seeds.bit_count() <= h+t:
            counts = Counter()
            for assignment in subassignments(seeds):
                history = assignment
                for name, eq in definitions:
                    if value(eq, history):
                        history |= name
                counts[history & exposed] += 1
        else:
            # Invert the exact Walsh means to get each exposed pattern's multiplicity.
            axes = list(bitlist(exposed))
            local = LocalMoment(part, [eq for _, eq in definitions],
                                {j: {bit} for j, bit in enumerate(axes)})
            weights = walsh(local.mean(s) for s in range(1 << t))
            scale = Fraction(1 << seeds.bit_count(), 1 << t)
            counts = {}
            for s, weight in enumerate(weights):
                amount = weight * scale
                assert amount >= 0 and amount.denominator == 1
                if amount:
                    counts[apply(axes,s)] = int(amount)
        assert sum(counts.values()) == 1 << seeds.bit_count()
        groups.append(Group(exposed, tuple(counts.items())))
    return groups


def cut_ranks(phase, groups):
    """GF(2) ranks of the coefficients connecting nonempty prefix and suffix monomials."""
    prefix = 0
    ranks = []
    for group in groups:
        prefix |= group.axes
        columns, rows = {}, defaultdict(int)
        for term in phase:
            left, right = term & prefix, term & ~prefix
            if left and right:
                j = columns.setdefault(right, len(columns))
                rows[left] ^= 1 << j
        ranks.append(len(basis(rows.values())))
    return ranks


@dataclass
class Sum:
    gap: int
    mass: int
    widths: tuple


def residual_sum(phase, groups, budget):
    # Leave the common suffix implicit. Activate a term on its first touched group.
    position = {axis:i for i,group in enumerate(groups) for axis in bitlist(group.axes)}
    entering = [set() for _ in groups]
    for term in phase:
        if term:
            first = min(position[axis] for axis in bitlist(term))
            entering[first].add(term)
    one = frozenset({0})
    zero = frozenset()
    current = {one if 0 in phase else zero: 1}
    widths = [1]
    for group, terms in zip(groups, entering):
        following = defaultdict(int)
        for ones, count in group.outcomes:
            contribution = restricted(terms, group.axes, ones)
            for remainder, weight in current.items():
                tail = frozenset(restricted(remainder, group.axes, ones) ^ contribution)
                following[tail] += weight*count
                if len(following) > budget:
                    raise BudgetExceeded('distinct residual functions exceed budget')
        current = following
        widths.append(len(current))
    return Sum(current.get(zero,0)-current.get(one,0), sum(current.values()), tuple(widths))


def interaction_order(phase, groups):
    """Visit adjacent groups first, breaking ties in the original gate-derived order."""
    owners = {axis:i for i,group in enumerate(groups) for axis in bitlist(group.axes)}
    neighbors = [set() for _ in groups]
    for term in phase:
        indices = {owners[axis] for axis in bitlist(term)}
        for i in indices:
            neighbors[i].update(indices - {i})
    order = []
    seen = set()
    for root in range(len(groups)):
        if root in seen:
            continue
        stack = [root]
        while stack:
            i = stack.pop()
            if i not in seen:
                seen.add(i)
                order.append(groups[i])
                stack.extend(sorted(neighbors[i] - seen, reverse=True))
    return order


@dataclass
class CutProfile:
    order: str
    ranks: tuple
    upper_states: int
    lower_states: int


def parity_profile(circuit, output, mask, branch_budget=None):
    """Certify widths in both gate-derived orders without building residual tables."""
    budget = checked_budget(circuit, 4, branch_budget)
    plan = make_plan(compile_joint(circuit, output))
    if type(mask) is not int or not 0 <= mask < 1 << len(plan.guards):
        raise ValueError('parity mask exceeds the compiled guard width')
    groups = input_groups(plan, budget)
    phase = set()
    for bit in bitlist(mask):
        phase ^= plan.guards[bit.bit_length()-1]
    full = all(len(group.outcomes) == 1 << group.axes.bit_count() for group in groups)
    profiles = []
    for name, order in [('gate', groups), ('interaction', interaction_order(phase, groups))]:
        ranks = tuple(cut_ranks(phase, order))
        peak = max(ranks, default=0)
        profiles.append(CutProfile(name, ranks, 2 << peak, (1 << peak) if full else 1))
    return profiles


def ordered_sum(phase, groups, budget):
    try:
        return residual_sum(phase, groups, budget)
    except BudgetExceeded:
        alternative = interaction_order(phase, groups)
        if alternative == groups:
            raise
        return residual_sum(phase, alternative, budget)


def fair_summary(compiled, inverse_error, budget):
    plan = make_plan(compiled)
    try:
        groups = input_groups(plan,budget)

        def moment(mask):
            phase = set()
            for bit in bitlist(mask):
                phase ^= plan.guards[bit.bit_length()-1]
            result = ordered_sum(phase, groups, budget)
            return Fraction(result.gap, result.mass)

        interval = pattern_interval(len(plan.guards), plan.target, moment, inverse_error)
    except BudgetExceeded:
        return None
    lo, hi = interval.lower, interval.upper
    if compiled.flip:
        lo, hi = 1-hi, 1-lo
    return Certificate('equal residual functions on fair inputs', lo, hi)


def coherent_summary(circuit, output, budget):
    sites = sorted({output} | {q for gate in circuit for q in gate[1:]})
    order = []
    phase, variables, h = decision_polynomial(compact_gates(circuit,sites), sites.index(output),
                                              retirement_order=order)
    assert sum(order) == variables and h % 2 == 0
    groups = [Group(bit, ((0,1),(bit,1))) for bit in order]
    try:
        result = ordered_sum(phase, groups, budget)
    except BudgetExceeded:
        return None
    p = (1-Fraction(result.gap,1 << (h//2)))/2
    return Certificate('exact coherent residual functions', p, p)
