"""Post-score 112 check. Count the least cyclic probe cost of every offset triple.

No project learner, simulator or scoring code is imported. Bit j of a pair's
mask means coefficient pair j separates its two residues. Three nonempty
pairwise masks need a *common* bit for a single coloring to work.
"""
from itertools import combinations
import json
from math import comb
from pathlib import Path


def masks(offsets, k):
    def separating(dy, dx):
        return sum(1 << (a*k+b) for a in range(k) for b in range(k) if (a*dy+b*dx) % k)
    cache = {}
    table = []
    for y, x in offsets:
        row = []
        for u, v in offsets:
            delta = (y-u, x-v)
            if delta not in cache:
                cache[delta] = separating(*delta)
            row.append(cache[delta])
        table.append(row)
    return table


def possible(table, i, j, l):
    return table[i][j] & table[i][l] & table[j][l]


def audit(record):
    offsets = [(y, x) for y in range(-6, 7) for x in range(-6, 7) if y or x]
    total = comb(len(offsets), 3)
    remaining = combinations(range(len(offsets)), 3)
    tables, histogram = {}, {}
    before = total
    for k in range(3, 49):
        if 48 % k:
            continue
        table = tables[k] = masks(offsets, k)
        remaining = [triple for triple in remaining if not possible(table, *triple)]
        if before > len(remaining):
            histogram[k] = before-len(remaining)
        before = len(remaining)
        if not remaining:
            break
    if remaining or sum(histogram.values()) != total:
        raise ValueError('Some triples are unresolved')
    result = record['result']
    actions = [a for w in result['worlds'] for a in w['actions']]
    if record['study'] != 112 or result['pilot'] or len(actions) != 48:
        raise ValueError('Expected full study 112')
    for action in actions:
        triple = [offsets.index(tuple(d)) for d in action['truth']]
        k, a, b = action['plan']
        if (k not in tables or not 0 <= a < k or not 0 <= b < k
                or not possible(tables[k], *triple) & (1 << (a*k+b))
                or any(possible(t, *triple) for h, t in tables.items() if h < k)):
            raise ValueError('Recorded plan is invalid or nonminimal in this family')
    return dict(triples=total, minimum_panels=histogram, verified_plans=len(actions),
                mean_panels=sum(k*v for k, v in histogram.items())/total)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/112-stencil/summary.json'
    print(json.dumps(audit(json.loads(path.read_bytes())), sort_keys=True))
