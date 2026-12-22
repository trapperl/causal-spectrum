"""Read reachable affine directions and parity biases of independent source blocks."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import reduce
from operator import or_

from affine_branch_expansion import make_plan
from bqp_experiment_v5 import bitlist, BudgetExceeded
from cancellation_geometry_v44 import walsh
from joint_pattern import Compiled
from quadratic_sector import pull
from residual_summaries import Group, input_groups, restricted


@dataclass
class BlockModel:
    guards: tuple
    groups: list
    dimension: int
    linear_bias: Fraction

    @property
    def contraction(self):
        if self.dimension == 0:
            return Fraction(0)
        rho = self.linear_bias
        return 1 - (1-rho)*(1-rho*rho)/(4*self.dimension)


def block_model(guards, groups, max_dimension=7, max_bias=Fraction(3,4)):
    """Keep the full law in affine coordinates, including its missing patterns."""
    if type(max_dimension) is not int or max_dimension < 1 or not 0 <= max_bias < 1:
        raise ValueError('require positive dimension cap and bias cap in [0,1)')
    substitutions = {}
    offset = dimension = 0
    rho = Fraction(0)
    reduced = []
    for group in groups:
        # With frequent points first, the basis also certifies a lower bound
        # on both signs of every nonconstant parity when a dense Walsh table is costly.
        ordered = sorted(group.outcomes, key=lambda row: -row[1])
        origin, minimum = ordered[0]
        directions = []
        pivots = {}
        encoded = []
        total = sum(count for _,count in ordered)
        for point,count in ordered:
            remainder = point ^ origin
            code = 0
            while remainder:
                pivot = remainder.bit_length()-1
                row = pivots.get(pivot)
                if row is None:
                    if len(directions) == max_dimension:
                        return None
                    axis = 1 << len(directions)
                    directions.append(point ^ origin)
                    pivots[pivot] = remainder, code ^ axis
                    minimum = count
                    code = axis
                    break
                remainder ^= row[0]
                code ^= row[1]
            encoded.append((code,count))
        d = len(directions)
        for physical in bitlist(group.axes):
            expr = {1 << (offset+j) for j,v in enumerate(directions) if v & physical}
            if origin & physical:
                expr.add(0)
            substitutions[physical] = expr
        if not d:
            continue
        if d <= 7:
            counts = [0]*(1 << d)
            for code,count in encoded:
                counts[code] = count
            spectrum = walsh(counts)
            local_bias = Fraction(max(map(abs, spectrum[1:])), total)
        else:
            local_bias = 1-Fraction(2*minimum,total)
        if local_bias > max_bias:
            return None
        rho = max(rho, local_bias)
        dimension = max(dimension,d)
        outcomes = tuple((code << offset,count) for code,count in encoded)
        reduced.append(Group(((1 << d)-1) << offset, outcomes))
        offset += d
    return BlockModel(tuple(pull(guard,substitutions) for guard in guards), reduced, dimension, rho)


def conditional_models(plan, budget, max_dimension=7, max_bias=Fraction(3,4)):
    """Try one original fair seed, requiring valid block models on both of its values."""
    seed_mask = (1 << plan.seeds)-1
    frequency = Counter()
    for poly in (*plan.equations,*plan.guards):
        frequency.update(bitlist(reduce(or_, poly, 0) & seed_mask))
    for bit in sorted(frequency, key=lambda v: (-frequency[v], v)):
        models = []
        for value in (0,bit):
            polys = tuple(restricted(p,bit,value) for p in (*plan.guards,*plan.equations))
            h = len(plan.equations)
            branch = make_plan(Compiled(plan.seeds+h, h, polys, plan.target, False))
            try:
                groups = input_groups(branch, budget)
            except BudgetExceeded:
                break
            model = block_model(branch.guards, groups, max_dimension, max_bias)
            if model is None:
                break
            models.append(model)
        if len(models) == 2:
            return bit, models
    return None
