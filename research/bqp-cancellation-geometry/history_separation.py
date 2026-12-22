"""Exact row projection and independently checkable whole-circuit certificates."""
from collections import Counter
from fractions import Fraction as F

from backward_relations import pull
from bqp_experiment_v5 import parity
from influence_space import compile_actions, root


def _add(out, key, value):
    new = out.get(key, 0) + value
    if new:
        out[key] = new
    else:
        out.pop(key, None)


def _axpy(out, vec, weight):
    if weight:
        for key, value in vec.items():
            _add(out, key, weight*value)


def _dot(a, b):
    if len(a) > len(b):
        a, b = b, a
    return sum((x*b[k] for k, x in a.items() if k in b), F(0))


def _words(entry):
    frame, gate, _, _ = entry
    if gate[0] == 'Z':
        yield pull(frame, 0, 1 << gate[1], F(1))
        return
    assert gate[0] == 'CCX'
    _, a, b, c = gate
    # I + (X_c-I)(I-Z_a)(I-Z_b)/4
    for label in range(8):
        x = (1 << c) if label & 4 else 0
        z = ((1 << a) if label & 1 else 0) | ((1 << b) if label & 2 else 0)
        coeff = F(-1 if parity(label) == 0 else 1, 4) + (label == 0)
        yield pull(frame, x, z, coeff)


class Problem:
    """Time indices 1..length. Coordinates are labels in the Clifford frame."""
    def __init__(self, circuit, output=0):
        _, _, self.width, _, ops, ids = compile_actions(circuit, output, masked=False)
        table = [tuple(_words(op)) for op in ops]
        self.steps = [None]+[table[i] for i in ids]
        self.length = len(ids)
        self.terminal = {(self.length, 0): F(1)}

    def column(self, t, i):
        out = {}
        for x, z, a in self.steps[t]:
            _add(out, i ^ x, -a if parity(z & i) else a)
        return out

    def row(self, key):
        t, i = key
        if not (1 <= t <= self.length and 0 <= i < 1 << self.width):
            raise ValueError('invalid equation index')
        row = {key: F(1)}
        previous = self.column(t, i)  # Each gate in this frame is symmetric.
        if t == 1:
            return row, previous.get(0, F(0))
        row.update({(t-1, j): -a for j, a in previous.items()})
        return row, F(0)

    def violations(self, vector):
        # All inner products with all equations, including the homogeneous
        # first equation for a difference of paths. Missing entries are zero.
        out = vector.copy()
        for (t, i), x in vector.items():
            if t < self.length:
                for j, a in self.column(t+1, i).items():
                    _add(out, (t+1, j), -a*x)
        return out


def _report(problem, weights, residual, estimate):
    norm2 = _dot(residual, residual)
    error2 = problem.length * norm2
    err = root(error2)
    low, high = max(F(-1), estimate-err), min(F(1), estimate+err)
    assert low <= high
    third = F(1, 3)
    label = ('NO' if low >= third else 'YES' if high <= -third else
             'GAP' if low > -third and high < third else 'UNRESOLVED')
    info = dict(label=label, length=problem.length, width=problem.width,
                center=estimate, error_squared=error2, sign=(low, high),
                interval=((1-high)/2, (1-low)/2), certificate=dict(weights))
    # Compare exactly for a promise-only conclusion, even at a rounded endpoint.
    if label == 'UNRESOLVED':
        if estimate > -third and (estimate+third)**2 > error2:
            info['promise_label'] = 'NO'
        elif estimate < third and (third-estimate)**2 > error2:
            info['promise_label'] = 'YES'
    if not error2:
        info['probability'] = (1-estimate)/2
    return info


def verify(circuit, output, certificate):
    """Rebuild only the supplied rows, with no search or trajectory simulation."""
    problem = Problem(circuit, output)
    residual = problem.terminal.copy()
    estimate = F(0)
    for key, weight in certificate.items():
        row, rhs = problem.row(key)
        _axpy(residual, row, -F(weight))
        estimate += F(weight)*rhs
    return _report(problem, certificate, residual, estimate)


def solve(circuit, output=0, *, limit=128, exact=False):
    """Greedy search with exact refits. limit=None removes the row cap."""
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError('expected a nonnegative row cap or None')
    problem = Problem(circuit, output)
    residual = problem.terminal.copy()
    estimate = F(0)
    weights, ortho = {}, []
    stats = Counter()
    trace = []
    while True:
        answer = _report(problem, weights, residual, estimate)
        error2 = answer['error_squared']
        if (not error2 or
                (not exact and (answer['label'] != 'UNRESOLVED' or 'promise_label' in answer))):
            break
        scores = problem.violations(residual)
        stats['nonzero scores'] += len(scores)
        assert scores
        key = max(scores, key=lambda j: (abs(scores[j]), j))
        mass = error2/problem.length
        if limit is not None and len(ortho) >= limit:
            answer['reason'] = 'row cap'
            if error2 >= F(1, 9):
                # Delta = (2/3) residual / mass has norm <= 2 sqrt(length).
                answer['challenge'] = {i: F(2, 3)*x/mass for i, x in residual.items()}
                answer['max_violation'] = F(2, 3)*abs(scores[key])/mass
            break
        row, rhs = problem.row(key)
        combo = {key: F(1)}
        for v, r, c, size in ortho:
            value = _dot(row, v)/size
            if value:
                _axpy(row, v, -value)
                _axpy(combo, c, -value)
                rhs -= value*r
        size = _dot(row, row)
        assert 0 < size <= 2 and _dot(residual, row) == scores[key]
        step = scores[key]/size
        _axpy(residual, row, -step)
        _axpy(weights, combo, step)
        estimate += rhs*step
        ortho.append((row, rhs, combo, size))
        after = _dot(residual, residual)
        assert after == mass-scores[key]**2/size
        trace.append((key, mass, abs(scores[key]), after))
    stats['rows'] = len(ortho)
    answer.update(stats=dict(stats), trace=trace)
    return answer
