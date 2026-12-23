"""Discover groups of devices whose unexpected readings coincide."""
from itertools import combinations
from operator import index

from logic_rules import binary_array, masks


def discover(errors):
    """Return contiguous component IDs in order of each group's first device.

    Each input row is one episode. Each column flags when a device's reading
    disagreed with its expected response to a known memory. The algorithm
    needs no device labels, error rates or prescribed number of groups.

    Under random alignment of two columns with a and b errors in n episodes,
    the overlap has mean ab/n and variance ab(n-a)(n-b)/(n²(n-1)). Connect
    devices whose overlap exceeds the mean by more than four standard
    deviations. The integer comparison is exact. The cutoff is a heuristic,
    not a calibrated significance guarantee. Constant columns stay alone.
    Connected components suggest common failures, without identifying a cause.
    """
    errors = binary_array(errors)
    n = len(errors)

    def linked(x,y):
        a,b = x.bit_count(),y.bit_count()
        excess = n*(x & y).bit_count() - a*b
        variance_term = a*b*(n-a)*(n-b)
        return variance_term > 0 and excess > 0 and excess**2*(n-1) > 16*variance_term

    return _components(masks(errors),linked)


def discover_unlabeled(votes, hits, misses):
    """Detect unusually low disagreement without using answers for these rows.

    All devices must vote on the same two alternatives within a row. Under
    independent errors with a common calibrated hit rate p, two votes differ
    with probability d = 2p(1-p), regardless of which choice is right. Link
    them if the disagreement count falls more than four binomial standard
    deviations below n*d. Use integer counts from a separate calibration.
    This heuristic assumes independent episodes and stable error rates.
    Device reliability differences or a calibration shift can distort links.
    """
    votes = binary_array(votes)
    hits,misses = index(hits),index(misses)
    if min(hits,misses) < 0 or hits+misses == 0:
        raise ValueError('Need nonnegative calibration counts with positive total')
    n = len(votes)
    num = 2*hits*misses
    den = (hits+misses)**2
    variance_term = n*num*(den-num)

    def linked(x,y):
        deficit = n*num - (x ^ y).bit_count()*den
        return deficit > 0 and deficit**2 > 16*variance_term

    return _components(masks(votes),linked)


def _components(columns, linked):
    width = len(columns)
    neighbors = [[] for _ in columns]
    for i,j in combinations(range(width),2):
        if linked(columns[i],columns[j]):
            neighbors[i].append(j)
            neighbors[j].append(i)

    groups = [-1]*width
    label = 0
    for start in range(width):
        if groups[start] != -1:
            continue
        groups[start] = label
        pending = [start]
        while pending:
            for other in neighbors[pending.pop()]:
                if groups[other] == -1:
                    groups[other] = label
                    pending.append(other)
        label += 1
    return groups


def co_membership_score(predicted, truth):
    """Count each unordered device pair once, ignoring arbitrary label names."""
    if len(predicted) != len(truth):
        raise ValueError('One predicted and true group per device required')
    counts = dict(tp=0,fp=0,tn=0,fn=0)
    for i,j in combinations(range(len(predicted)),2):
        same = predicted[i] == predicted[j]
        actual = truth[i] == truth[j]
        if same:
            counts['tp' if actual else 'fp'] += 1
        else:
            counts['fn' if actual else 'tn'] += 1
    return counts
