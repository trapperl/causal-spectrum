"""Check both sides of the moment proof system. The verifier does not use SciPy."""
from fractions import Fraction as F
from invariant_spaces import Plan


def conditions(plan):
    """Homogeneous parity equations on signs. Bit zero fixes the constant."""
    yield 1
    for j, rule in plan.rules.items():
        for i, a in rule.items():
            if a:
                yield (1 << j) ^ (1 << i)
    for j, pairs in plan.parts.items():
        for a, b in pairs:
            yield (1 << j) ^ (1 << a) ^ (1 << b)


def check_flip(plan, mask):
    if type(mask) is not int or mask < 0 or mask.bit_length() > len(plan.keys):
        return False
    return bool(mask & (1 << plan.target)) and all(
        (eq & mask).bit_count() % 2 == 0 for eq in conditions(plan))


def flip(plan):
    """Find any coordinate sign change preserving each rule and reversing the output."""
    pivots = {}
    for row in conditions(plan):
        while row:
            p = row.bit_length()-1
            if p not in pivots:
                pivots[p] = row
                break
            row ^= pivots[p]
    row = 1 << plan.target
    while row:
        p = row.bit_length()-1
        if p not in pivots:
            sol = 1 << p
            for q in sorted(pivots):
                if (pivots[q] & sol).bit_count() % 2:
                    sol |= 1 << q
            if not check_flip(plan, sol):
                raise ArithmeticError('inconsistent parity solution')
            return sol
        row ^= pivots[p]
    return None


def point(plan, values):
    """Return the signed objective only after checking ALL constraints exactly."""
    if len(values) != len(plan.keys):
        raise ValueError('wrong number of coordinates')
    m = tuple(map(F, values))
    if m[0] != 1 or any(abs(x) > 1 for x in m):
        raise ValueError('failed constant or box constraint')
    for row in plan.rows():
        if sum((a*m[i] for i, a in row.items()), F(0)) > 0:
            raise ValueError('failed moment constraint')
    return m[plan.target]


def verify(plan, proof):
    """Verify a certified interval, feasible inner endpoints and optional symmetry."""
    interval = plan.verify(proof['certificate'])['interval']
    mask = proof.get('flip')
    if mask is not None and not check_flip(plan, mask):
        raise ValueError('invalid sign change')
    feasible = [point(plan, m) for m in proof['points'].values()]
    if mask is not None:
        feasible += [-x for x in feasible]
    low, high = interval
    inside = None
    if feasible:
        inside = ((1-max(feasible))/2, (1-min(feasible))/2)
        if not low <= inside[0] <= inside[1] <= high:
            raise ValueError('inconsistent bounds')
    if low > F(1,3) and high < F(2,3):
        verdict = 'GAP'
    elif high < F(2,3):
        verdict = 'NO under promise'
    elif low > F(1,3):
        verdict = 'YES under promise'
    elif inside is not None and inside[0] <= F(1,3) and inside[1] >= F(2,3):
        verdict = 'both sides feasible'
    elif mask is not None:
        verdict = 'symmetric under promise'
    else:
        verdict = 'unverified'
    return dict(verdict=verdict, outer=interval, inner=inside,
                tight=(inside == interval), symmetric=(mask is not None))


def audit(plan, iterations=10000):
    result = plan.joint(iterations, witnesses=True)
    accepted = {}
    for side, values in result['unverified_points'].items():
        try:
            point(plan, values)
        except ValueError:
            continue
        accepted[side] = values
    proof = dict(certificate=result['certificate'], points=accepted, flip=flip(plan))
    return verify(plan, proof), proof


def check(circuit, output, proof, **options):
    """Rebuild from gates. Supply the same width and expansion options as in search."""
    return verify(Plan(circuit, output, **options), proof)
