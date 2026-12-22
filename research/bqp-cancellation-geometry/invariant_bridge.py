"""Certify a scalar overlap on an entire prefix subspace using two Clifford sums."""
from fractions import Fraction as F
from bqp_experiment_v5 import normalize, phase_polynomial
from predictive_compiler import quadratic_sum
from invariant_spaces import Plan, _result


def _amplitude(gates):
    phase, live, h = phase_polynomial(gates)
    assert not h % 2 and all(x.bit_count() <= 2 for x in phase)
    return F(quadratic_sum(live, phase), 1 << (h//2))


def moments(relative, old):
    """Return tr(W)/D and tr(W^T W)/D. W compresses relative to fresh zeros."""
    wires = sorted({q for g in relative for q in g[1:]})
    pos = {q: i for i, q in enumerate(wires)}
    circuit = [(g[0], *(pos[q] for q in g[1:])) for g in relative]
    n = len(wires)
    bell, copy = [], []
    for q, i in pos.items():
        if q in old:
            bell += [('H', i), ('CX', i, i+n)]
        else:
            copy.append(('CX', i, i+n))
    alpha = _amplitude(bell+circuit+bell[::-1])
    prep = bell+circuit
    beta = _amplitude(prep+copy+prep[::-1])
    assert alpha**2 <= beta <= 1
    return alpha, beta


def detect(circuit, output=0):
    """Find the preceding measured-wire H and condition the intervening gates."""
    gs = normalize(circuit, output, 0)
    end = len(gs)-1
    flip = 0
    while end >= 0 and gs[end] == ('X', output):
        flip ^= 1
        end -= 1
    if end < 0 or gs[end] != ('H', output):
        return None
    branches = [[], []]
    for cut in range(end-1, -1, -1):
        g = gs[cut]
        if g == ('H', output):
            # Chronological order is branch 1 then inverse branch 0.
            relative = branches[1][::-1]+branches[0]
            old = {q for gate in gs[:cut] for q in gate[1:]}
            alpha, beta = moments(relative, old)
            return dict(cut=cut, alpha=alpha, beta=beta, scalar=alpha**2 == beta,
                        factor=(-1)**flip * alpha, flip=flip,
                        branch_lengths=tuple(map(len, branches)))
        if g[-1] == output:
            return None
        if output in g[1:-1]:
            rest = tuple(q for q in g[1:] if q != output)
            branches[1].append(('X' if len(rest) == 1 else 'CX', *rest))
        elif g[0] != 'CCX':
            branches[0].append(g)
            branches[1].append(g)
        else:
            return None
    return None


def solve(circuit, output=0, **options):
    """Remove each proved scalar block. Bound the remaining prefix once."""
    gs = normalize(circuit, output, 0)
    factor = F(1)
    steps = []
    while True:
        result = detect(gs, output)
        if result is None or not result['scalar']:
            break
        steps.append(result)
        factor *= result['factor']
        gs = gs[:result['cut']]
        if abs(factor) < F(1, 3):
            ans = _result(-abs(factor), abs(factor))
            ans.update(steps=steps, remaining=len(gs), factor=factor)
            return ans
    lo, hi = Plan(gs, output, **options).forward()['interval']
    bounds = [factor*(1-2*p) for p in (lo, hi)]
    ans = _result(min(bounds), max(bounds))
    ans.update(steps=steps, remaining=len(gs), factor=factor)
    return ans
