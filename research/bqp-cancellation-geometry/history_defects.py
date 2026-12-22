"""Exact local defect audit of a compact, explicitly proposed physical history.

A ket is a list of (rational coefficient, tuple of rational two-vectors).
A density is a mixture [(weight, ket), ...]. Each ket is normalized implicitly.
Qubit 0 comes first. Only overlaps are evaluated.
"""
from fractions import Fraction as F

from bqp_experiment_v5 import normalize


def product(bits):
    return [(1, tuple((1-b, b) for b in bits))]


def _ket(n, terms):
    out = []
    for c, factors in terms:
        vectors = tuple((F(x), F(y)) for x, y in factors)
        if len(vectors) != n:
            raise ValueError('expected one factor per wire')
        out.append((F(c), vectors))
    return tuple(out)


def _inner(a, b):
    total = F(0)
    for c, v in a:
        for d, w in b:
            value = c*d
            for (p, q), (x, y) in zip(v, w):
                value *= p*x+q*y
                if not value:
                    break
            total += value
    return total


def _apply(terms, gate):
    """Local action up to a single common normalization factor."""
    name, *qs = gate
    i = qs.pop()
    for c, v in terms:
        x, y = v[i]
        if name == 'H':
            yield c, v[:i]+((x+y, x-y),)+v[i+1:]
        elif name == 'ONE':
            yield c, v[:i]+((0, y),)+v[i+1:]
        else:
            # I + product of control projectors times (X-I) on target.
            yield c, v
            w = list(v)
            for j in qs:
                w[j] = (0, v[j][1])
            w[i] = (y-x, x-y)
            yield c, tuple(w)


def _density(n, terms):
    out = []
    for weight, ket in terms:
        a = _ket(n, ket)
        norm2 = _inner(a, a)
        if norm2 <= 0 or F(weight) < 0:
            raise ValueError('a mixture needs nonzero kets and nonnegative weights')
        out.append((F(weight), a, norm2))
    if sum(t[0] for t in out) != 1:
        raise ValueError('mixture weights must sum to one')
    return out


def _overlap(left, right):
    return sum(w*v*_inner(a, b)**2/(x*y) for w, a, x in left for v, b, y in right)


def audit(circuit, output, n, history):
    """history contains one proposed density AFTER each gate. Input is fixed."""
    gates = normalize(circuit, output, 0)
    if n <= output or any(i >= n for g in gates for i in g[1:]):
        raise ValueError('wire out of range')
    if len(gates) != len(history) or not gates:
        raise ValueError('expected one proposed density per gate and a nonempty circuit')
    prev = _density(n, [(1, product([0]*n))])
    defects = []
    for gate, snapshot in zip(gates, history):
        predicted = _density(n, [(w, _apply(a, gate)) for w, a, _ in prev])
        trial = _density(n, snapshot)
        q = _overlap(predicted, predicted)+_overlap(trial, trial)-2*_overlap(predicted, trial)
        assert q >= 0
        defects.append(q)
        prev = trial
    p = sum(w*_inner(a, tuple(_apply(a, ('ONE', output))))/z for w, a, z in prev)
    worst = max(range(len(gates)), key=defects.__getitem__)
    return dict(trial_probability=p, squared_defects=tuple(defects),
                total=sum(defects), worst_gate=worst+1,
                probability_error_squared_bound=len(gates)*sum(defects))
