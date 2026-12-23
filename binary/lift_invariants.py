"""Exploratory 030 follow-up. Fit ONE rule from certified per-map laws.

The search receives the rational transition matrix alongside each certified
quadratic. The final verifier uses direct substitution on an exact unisolvent
grid, independent of the coefficient-expansion routine used to label examples.
"""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product
import json
from pathlib import Path

import numpy as np

import batch_math as mathlab
from batch_experiment import Ranker


BASIS = ('B', 'C', 'D', 'E', 'F')
TERMS = [()] + [(k,) for k in BASIS] + list(combinations_with_replacement(BASIS, 2))


def features(row):
    vals = dict(zip(BASIS, row))
    return [1 if not t else vals[t[0]] if len(t) == 1 else vals[t[0]]*vals[t[1]]
            for t in TERMS]


def examples(summary):
    """Replay the original learner and verify successes against all published counts."""
    col = summary['score_columns'].index('proved/search')
    for j in range(16):
        base = 3200000 + 100*j
        m = mathlab._maps(base, 128)
        x = mathlab._paths(base, 7300, m/72., 8, 12, .0001)
        val = mathlab._paths(base, 7301, m/72., 8, 9, 0.)
        w = mathlab._integer_proposals(x, val, Ranker())[:, 0]
        passed = 0
        for matrix, vec in zip(m, w):
            if any(mathlab.certificate(matrix, 72, vec)):
                continue
            passed += 1
            a, b, c, d, e, f = map(int, matrix.ravel())
            if a != 72 or e*72 != 72**2 + b*d or d == 0 or not vec[0]:
                raise ValueError('Outside the fitted family')
            row = tuple(F(v, 72) for v in (b, c, d, e, f))
            law = tuple(F(int(t)*d, 72*int(vec[0])) for t in vec)
            yield j, row, law
        if passed != summary['block_scores'][j][col]:
            raise ValueError('Published proof count differs from replay')


def fit(examples):
    """Enumerate supports through size three, using exact checks after proposal."""
    rows = [features(key) for key in examples]
    design = np.array(rows, float)
    rules = []
    for outputs in zip(*examples.values()):
        y = np.array(outputs, float)
        for subset in (s for n in range(1, 4) for s in combinations(range(len(TERMS)), n)):
            x = design[:, subset]
            w, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
            if rank != len(subset) or abs(x @ w-y).max() > 1e-8:
                continue
            proposal = {i: F(float(v)).limit_denominator(48) for i, v in zip(subset, w)}
            if all(sum(row[i]*v for i, v in proposal.items()) == target
                   for row, target in zip(rows, outputs)):
                rules.append(proposal)
                break
        else:
            raise ValueError('No exact sparse rule recovered')
    return rules


def apply(rules, row):
    x = features(row)
    return tuple(sum(x[i]*v for i, v in rule.items()) for rule in rules)


def verify_family(rules):
    """Check all parameter values by polynomial interpolation over the rationals."""
    if (len(rules) != 5 or rules[0] != {TERMS.index(('D',)): F(1)}
            or any(not isinstance(c, F) or i not in range(len(TERMS))
                   for r in rules for i, c in r.items())):
        raise ValueError('Invalid rule or missing nontriviality witness')
    # E=1+BD is multi-affine. Products of <=2 entries have degree <=2 in
    # each parameter. Substituting the affine motion twice as a product
    # adds at most two. Degree in each state variable is <=2.
    count = 0
    for b, c, d, f in product(range(-2, 3), repeat=4):
        e = 1+b*d
        a0, a1, a2, a3, a4 = apply(rules, (b, c, d, e, f))
        def h(x, y):
            return a0*x*x+a1*x*y+a2*y*y+a3*x+a4*y
        for x, y in product(range(-1, 2), repeat=2):
            if h(x+b*y+c, d*x+e*y+f) != h(x, y):
                raise ValueError('A nonzero polynomial residue was found')
            count += 1
    return count


def derive(summary):
    data = list(examples(summary))
    train = {row: w for j, row, w in data if j < 8}
    rules = fit(train)
    checks = verify_family(rules)
    held = {row: w for j, row, w in data if j >= 8 and row not in train}
    all_maps = {tuple(map(int, m.ravel())) for j in range(16)
                for m in mathlab._maps(3200000+j*100, 128)}
    return dict(study='030', stage='exploratory', certified_examples=len(data),
                distinct_maps=len(all_maps), distinct_certified=len(train)+len(held),
                training_maps=len(train), unseen_certified_maps=len(held),
                heldout_agreement=sum(apply(rules, r) == w for r, w in held.items()),
                formula={k: {''.join(TERMS[i]) or '1': str(v) for i, v in r.items()}
                         for k, r in zip(mathlab.BASIS, rules)},
                substitution_checks=checks)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/030-identity-check/summary.json'
    print(json.dumps(derive(json.loads(path.read_text())), indent=2))
