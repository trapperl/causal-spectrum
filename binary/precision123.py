"""Independent rational reference for the 123 gate, conditional on the recorded features."""
from collections import defaultdict
from fractions import Fraction
import json

import fork123 as gate
import shared_run
import train123


def coefficients(rows):
    """Solve the positive definite normal equations by exact LDL transpose factorization."""
    p = len(gate.NAMES)
    columns = list(zip(*(r[-1] for r in rows), strict=True))
    if len(columns) != p:
        raise ValueError('Wrong feature dimension')
    reward = [gate.reward(r[3], r[4]) for r in rows]
    def dot(a, b):
        return sum(x*y for x, y in zip(a, b, strict=True))

    lower = [[Fraction(i == j) for j in range(p)] for i in range(p)]
    diagonal, forward = [], []
    for i, x in enumerate(columns):
        for j in range(i):
            reduction = sum(lower[i][k]*diagonal[k]*lower[j][k] for k in range(j))
            lower[i][j] = (dot(x, columns[j])-reduction)/diagonal[j]
        diagonal.append(dot(x, x)+gate.RIDGE-sum(lower[i][j]**2*diagonal[j] for j in range(i)))
        forward.append(dot(x, reward)-dot(lower[i][:i], forward))
    beta = [Fraction(0)]*p
    for i in reversed(range(p)):
        beta[i] = forward[i]/diagonal[i]-sum(lower[j][i]*beta[j] for j in range(i+1, p))
    return beta


def audit(rows, model):
    if train123.train(rows) != model:
        raise ValueError('Training evidence or model differs')
    beta = coefficients(rows)
    if [round(gate.SCALE*w) for w in beta] != model['weights']:
        raise ValueError('Independent rational fit disagrees')
    groups = defaultdict(list)
    for seed, depth, step, a, b, word, x in rows:
        groups[seed, depth].append((step, x))
    if any([t for t, _ in g] != list(range(4, 20)) for g in groups.values()):
        raise ValueError('Incomplete fork coverage')
    cutoffs = {}
    future = Fraction(0)
    for t in reversed(range(4, 20)):
        cutoffs[t] = future
        values = [gate.value(beta, g[t-4][1]) for g in groups.values()]
        future = sum(max(future, v) for v in values)/len(values)
    changed = []
    signs = positives = decisions = 0
    for (seed, d), group in groups.items():
        exact, packed = 0, 0
        for t, x in group:
            a, b = gate.value(beta, x), gate.value(model['weights'], x)
            signs += (a > 0) != (b > 0)
            positives += b > 0
            take, take_int = a > cutoffs[t], b > model['cutoffs'][str(d)][t-4]
            decisions += take != take_int
            if take and not exact:
                exact = t
            if take_int and not packed:
                packed = t
        if exact != packed:
            changed.append(dict(seed=seed, horizon=d, rational=exact, integer=packed))
    return dict(source=shared_run.digest(rows), pairs=len(rows), goals=len(groups),
                positive_scores=positives, sign_changes=signs, threshold_changes=decisions,
                first_switch_changes=changed, max_absolute_score_bound=16*sum(map(abs, model['weights'])),
                largest_absolute_weight=max(map(abs, model['weights'])),
                largest_threshold=max(max(v) for v in model['cutoffs'].values()))


if __name__ == '__main__':
    folder = train123.ROOT/'123-outcomes'
    data = json.loads((folder/'pairs.json').read_bytes())
    fit = json.loads((folder/'model.json').read_bytes())
    print(json.dumps(audit(data, fit), sort_keys=True, separators=(',', ':')))
