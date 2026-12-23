"""Exploratory analysis of learned 021 responses, separate from the five tests.

Search for one differential equation shared by fitted responses. Only the
first eight blocks' selected rational coefficients enter the search. Fit
one or two monomials in input and output through cubic order, in integral
form to avoid noisy numerical derivatives. No simulator dependency.
"""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

GRID = np.linspace(0., 1., 257)
POWERS = [(j, degree-j) for degree in range(4) for j in range(degree+1)]


def normalized(fit):
    """Project along the learned endpoint and set its amplitude at one to one."""
    u, b, c = np.asarray(fit['u']), np.asarray(fit['b']), fit['c']
    end = (u+b)/(1+c)
    if not (end@end > 1e-12):
        raise ValueError('No identifiable direction at the endpoint')
    return GRID*((end@u)+(end@b)*GRID**2)/((end@end)*(1+c*GRID**2))


def discover(fits, robust=False):
    y = np.stack([normalized(fit) for fit in fits])
    if robust:
        y = np.median(y, axis=0, keepdims=True)
    # y(0) = 0 follows from all fitted numerators. Integrate each possible
    # right-hand side across z using its observed path in the feature matrix.
    raw = np.stack([GRID**m*y**k for m, k in POWERS], -1)
    design = np.cumsum((raw[:, 1:]+raw[:, :-1])*(.5/(len(GRID)-1)), 1)
    x, target = design.reshape(-1, len(POWERS)), y[:, 1:].ravel()
    trials = []
    for size in (1, 2):
        for columns in combinations(range(len(POWERS)), size):
            a = x[:, columns]
            w = np.linalg.lstsq(a, target, rcond=None)[0]
            loss = np.mean((a@w-target)**2)
            trials.append((float(loss), columns, w))
    loss, cols, weight = min(trials, key=lambda result: result[0])
    return dict(terms=[dict(z=POWERS[i][0], y=POWERS[i][1], weight=float(v))
                       for i, v in zip(cols, weight)], train_rmse=loss**.5,
                candidates=len(trials), curves=len(fits), median=robust)


def solve(terms):
    """Runge-Kutta with no observations after the origin."""
    def rhs(z, y):
        return sum(t['weight']*z**t['z']*y**t['y'] for t in terms)
    out = [0.]
    h = 1/(len(GRID)-1)
    for x in GRID[:-1]:
        y = out[-1]
        a = rhs(x, y)
        b = rhs(x+h/2, y+h*a/2)
        c = rhs(x+h/2, y+h*b/2)
        d = rhs(x+h, y+h*c)
        out.append(y+h*(a+2*b+2*c+d)/6)
    if not np.isfinite(out).all():
        raise ArithmeticError('The inferred equation diverged')
    return np.array(out)


def analyze(rows):
    # All refinements, regardless of simulator class, accuracy or factor match.
    fits = [row['refinement'] for row in rows[:256] if row['refinement']]
    rules = [discover(fits, robust) for robust in (False, True)]
    return {k: evaluate(rule, rows[256:]) for k, rule in zip(('pooled', 'median'), rules)}


def evaluate(rule, rows):
    y = solve(rule['terms'])
    test = np.stack([normalized(r['refinement']) for r in rows if r['refinement']])
    # The hidden normalized response enters only after selection and rollout.
    truth = np.tanh(4*GRID)/np.tanh(4.)
    def rmse(a, b):
        return float(np.mean((a-b)**2)**.5)
    return dict(rule, test_curves=len(test), test_rmse=rmse(y, test),
                linear_test_rmse=rmse(GRID, test), hidden_rmse=rmse(y, truth),
                hidden_max_error=float(abs(y-truth).max()))


def recording(path):
    text = path.read_text(encoding='utf-8')
    tape = json.loads(text.split('id="tape">', 1)[1].split('</script>', 1)[0])
    rows = tape['equations']
    expected = [(2300000+100*i, j) for i in range(16) for j in range(32)]
    if [(r['base'], r['index']) for r in rows] != expected:
        raise ValueError('Expected every world in original block order')
    return rows


if __name__ == '__main__':
    print(json.dumps(analyze(recording(Path(__file__).with_name('inquiry-lab.html'))), indent=2))
