"""Construct a quadratic slicing or prove that a cubic sign is below a threshold."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F

from bqp_experiment_v5 import bitlist, coordinate_reduce
from function_compiler import Unsupported
from joint_compiler import combine, _axis_pair, _triples, shared_parity
from parity_sets import (_tensor, _contraction, _independent, _span, _restrict,
                         basis, verifies, sliced_sum)
from predictive_compiler import forecast


@dataclass(frozen=True)
class Certificate:
    forms: tuple | None  # None means the promised magnitude has been excluded.
    bound: F             # upper bound on squared uniform bias, also on success
    ranks: tuple         # ranks of the successive restricted contractions
    tests: int
    terminal: str


def cancellation_plan(poly, threshold_sq, *, tests=None):
    """No probe cap by default. Threshold is a positive rational squared bias."""
    p = frozenset(poly)
    target = F(threshold_sq)
    if target <= 0 or any(m < 0 or m.bit_count() > 3 for m in p):
        raise ValueError('expected a positive threshold and a cubic or lower')
    if tests is not None and (type(tests) is not int or tests < 0):
        raise ValueError('expected a nonnegative rank test cap')
    cubic = frozenset(_triples(p))
    forms, ranks = [], []
    energy, count = F(1), 0

    def finish(reason, small=False):
        cuts = None if small else basis(forms)
        if cuts:
            # Retain only cuts that are needed in this specific list.
            for i in range(len(cuts)-1, -1, -1):
                shorter = cuts[:i] + cuts[i+1:]
                if verifies(p, shorter):
                    cuts = shorter
        if cuts is not None:
            assert verifies(p, cuts)
        else:
            assert energy < target
        return Certificate(cuts, energy, tuple(ranks), count, reason)

    while True:
        if energy < target:
            return finish('energy', True)
        if not cubic:
            return finish('quadratic')
        cut = shared_parity(cubic)
        if cut:
            forms.append(cut)
            return finish('one parity')
        h = 1
        while (1 << (h-1))*target < energy:
            h += 1
        rows = _tensor(cubic)
        # Try sparse contractions first. A complete high-rank scan is only
        # needed if no single coordinate works.
        chosen = None
        directions = _independent(rows, h)
        for v in sorted(rows, key=lambda b: (len(rows[b]), b)):
            if tests is not None and count >= tests:
                raise Unsupported('rank test cap')
            count += 1
            chosen = _contraction(rows, v, 2*h-2)
            if chosen is not None:
                break
        if chosen is None:
            # Even one coordinate of rank >= 2h forces contraction space
            # dimension >= 2h, since the common radical is in every kernel.
            assert len(directions) == h
            for v in _span(directions):
                if v.bit_count() <= 1:
                    continue
                if tests is not None and count >= tests:
                    raise Unsupported('rank test cap')
                count += 1
                chosen = _contraction(rows, v, 2*h-2)
                if chosen is not None:
                    break
        if chosen is None:
            # Every nonzero contraction in this h-space has rank at least 2h.
            size = 1 << h
            energy *= F(2*size-1, size*size)
            return finish('high ranks', True)
        rank = len(chosen)
        assert rank > 0 and not rank % 2
        ranks.append(rank)
        energy *= (1 + F(1, 1 << (rank//2)))/2
        # Eliminate the entire row space in the restricted coordinates.
        # A later pivot never uses an already eliminated bit.
        for form in basis(chosen):
            forms.append(form)
            cubic = _restrict(cubic, form)


def reduce_phase(plan):
    """Return live bits, phase and d with s = 2**d times the uniform bias."""
    if plan.impossible:
        return 0, frozenset(), None
    live, p = combine(plan)
    d = live.bit_count() - plan.hadamards - len(plan.checks)
    while True:
        used = cubic = 0
        for m in p:
            used |= m
            if m.bit_count() == 3:
                cubic |= m
        live = used  # averaging over unused bits has no effect
        if not cubic:
            break
        if live != cubic:
            degrees = Counter(b for m in p for b in bitlist(m))
            factor, p, removed = _axis_pair(p, live ^ cubic, degrees)
            new_live = live ^ removed
        else:
            result = coordinate_reduce(p, live)
            if result is None:
                break
            factor, p, new_live = result
        if not factor:
            return 0, frozenset(), None
        assert factor == 2
        d += 1 + new_live.bit_count() - live.bit_count()
        live = new_live
    return live, p, d


def solve(circuit, output=0, *, variables=2048, tests=10000, sums=4096):
    """A standalone decision pass. None removes the corresponding resource cap."""
    if sums is not None and (type(sums) is not int or sums < 0):
        raise ValueError('expected a nonnegative sum cap')
    try:
        plan = forecast(circuit, output, variables=variables)
        live, poly, d = reduce_phase(plan)
        if d is None:
            return dict(label='GAP', probability=F(1, 2), reason='exact zero')
        cert = cancellation_plan(poly, F(4)**(-d)/9, tests=tests)
    except (Unsupported, RecursionError) as exc:
        return dict(label='UNRESOLVED', reason=str(exc))
    info = dict(d=d, certificate=cert)
    if cert.forms is None:
        return dict(label='GAP', reason=cert.terminal, **info)
    cost = 1 << len(cert.forms)
    if sums is not None and cost > sums:
        return dict(label='UNRESOLVED', reason='quadratic sum cap', **info)
    try:
        z = sliced_sum(live, poly, cert.forms)
    except RecursionError:
        return dict(label='UNRESOLVED', reason='slice recursion limit', **info)
    sign = F(2)**d * F(z, 1 << live.bit_count())
    prob = (1-sign)/2
    assert 0 <= prob <= 1
    label = 'YES' if prob >= F(2, 3) else 'NO' if prob <= F(1, 3) else 'GAP'
    return dict(label=label, probability=prob, **info)
