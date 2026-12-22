"""Work back from a measured pattern through two interfering cubic phase layers."""
from fractions import Fraction
from functools import lru_cache
from itertools import product

from bqp_experiment_v5 import BudgetExceeded, binary_kernel, bitlist, local_rotation, toggle
from cancellation_geometry_v16 import derivative, quadratic_gap
from cancellation_geometry_v17 import span
from cancellation_geometry_v33 import affine_space
from cancellation_geometry_v51 import apply
from cancellation_geometry_v69 import Certificate
from joint_pattern import conjunction_cut, pattern_interval


@lru_cache(maxsize=8192)
def rotate_support(name, domains):
    """Each local domain is a four-bit set of labels I, X, Z, XZ."""
    choices = [tuple(k for k in range(4) if d >> k & 1) for d in domains]
    result = [0]*len(domains)
    for labels in product(*choices):
        x = sum((label & 1) << i for i,label in enumerate(labels))
        z = sum((label >> 1) << i for i,label in enumerate(labels))
        _, terms = local_rotation(name,x,z,len(labels))
        for a,b,_ in terms:
            for i in range(len(domains)):
                label = ((a >> i) & 1) | (((b >> i) & 1) << 1)
                result[i] |= 1 << label
    return tuple(result)


def forced_fair(prefix, wire, *, split_once=False):
    # Before the first multi-term gate the observable is one exact Pauli word.
    branches = [{wire:1 << 2}]
    for name,*qs in reversed(prefix):
        updated = []
        for domains in branches:
            before = tuple(domains.get(q,1) for q in qs)
            if any(d != 1 for d in before):
                after = rotate_support(name,before)
                if split_once and any(d.bit_count() > 1 for d in after):
                    labels = tuple(d.bit_length()-1 for d in before)
                    x = sum((v & 1) << i for i,v in enumerate(labels))
                    z = sum((v >> 1) << i for i,v in enumerate(labels))
                    _,terms = local_rotation(name,x,z,len(labels))
                    for a,b,_ in terms:
                        branch = domains.copy()
                        for i,q in enumerate(qs):
                            label = ((a >> i) & 1) | (((b >> i) & 1) << 1)
                            branch[q] = 1 << label
                        updated.append(branch)
                    split_once = False
                    continue
                domains.update(zip(qs,after))
            updated.append(domains)
        branches = updated
    return all(any(d & 0b0101 == 0 for d in domains.values()) for domains in branches)


def read_layers(prefix, required, flip):
    prefix = list(prefix)
    if not prefix or prefix[0][0] != 'H':
        return None
    ones = set(required)
    while prefix and prefix[-1][0] == 'X':
        _,q = prefix.pop()
        if q in required:
            ones.symmetric_difference_update((q,))
    wires = sorted(set(required).union(q for g in prefix for q in g[1:]))
    n = len(wires)
    site = {q:1 << i for i,q in enumerate(wires)}
    layer = {('H',q) for q in wires}
    if set(prefix[:n]) != layer:
        return None
    pos = n
    phases = []
    for _ in range(2):
        phase = set()
        while pos < len(prefix):
            # A phase word has a controlled flip in its second position.
            if (pos+2 < len(prefix) and prefix[pos+1][0] in ('X','CX','CCX')
                    and prefix[pos] == prefix[pos+2] == ('H',prefix[pos+1][-1])):
                toggle(phase, sum(site[q] for q in prefix[pos+1][1:]))
                pos += 3
            else:
                break
        if pos+n > len(prefix) or set(prefix[pos:pos+n]) != layer:
            return None
        pos += n
        phases.append(frozenset(phase))
    if pos != len(prefix):
        return None
    factors = tuple(site[q] for q in required)
    target = sum(1 << i for i,q in enumerate(required) if q in ones)
    return phases, n, factors, target, flip


def parity_mean(first, second, n, measured, budget):
    """Enumerate only nonzero Walsh bins of the readout derivative."""
    live = (1 << n)-1
    delta = derivative(second, measured)
    polar = [0]*n
    for m in delta:
        if m.bit_count() == 2:
            a,b = bitlist(m)
            polar[a.bit_length()-1] ^= b
            polar[b.bit_length()-1] ^= a
    equations = [(v, int(0 in derivative(delta,v))) for v in binary_kernel(polar,live)]
    origin, directions, _ = affine_space(equations,n)
    if 1 << len(directions) > budget:
        raise BudgetExceeded('output parity exceeds Walsh support cap')
    total = 0
    for move in span(directions):
        t = origin ^ move
        coeff = quadratic_gap(delta.symmetric_difference(bitlist(t)), live)
        shifted = derivative(first,t).symmetric_difference(bitlist(measured))
        total += coeff*quadratic_gap(shifted, live)
    return Fraction(total, 1 << (2*n))


def certificate(circuit, output, budget, inverse_error=4):
    prefix,required,flip = conjunction_cut(circuit, output)
    for q in required:
        if forced_fair(prefix,q,split_once=True):
            half = Fraction(1,2)
            if len(required) == 1:
                return Certificate('fair measured output',half,half)
            lo,hi = (half,Fraction(1)) if flip else (Fraction(0),half)
            return Certificate('fair required bit from backward Pauli support',lo,hi)
    parsed = read_layers(prefix, required, flip)
    if parsed is None:
        return None
    (first,second),n,factors,target,flip = parsed

    @lru_cache(None)
    def mean(mask):
        return parity_mean(first,second,n,apply(factors,mask),budget)

    def orient(method, lo, hi):
        if flip:
            lo,hi = 1-hi,1-lo
        return Certificate(method,lo,hi)

    failure_sum = Fraction(0)
    upper = Fraction(1)
    for i in range(len(factors)):
        try:
            sign = mean(1 << i)
        except BudgetExceeded:
            failure_sum += 1
            continue
        success = (1+(-sign if target >> i & 1 else sign))/2
        upper = min(upper,success)
        failure_sum += 1-success
        if upper < Fraction(2,3) and i+1 < len(factors):
            return orient('necessary measured bit', 0, upper)
    lower = max(Fraction(0), 1-failure_sum)
    local = orient('measured pattern marginal bounds', lower, upper)
    if local.label != 'UNRESOLVED':
        return local
    try:
        global_bound = pattern_interval(len(factors),target,mean,max(4,inverse_error))
    except BudgetExceeded:
        return None
    return orient('measured pattern parity evidence', max(lower,global_bound.lower),
                  min(upper,global_bound.upper))
