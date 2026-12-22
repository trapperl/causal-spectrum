"""When prices fail, prove that every combination blocks another request."""
from fractions import Fraction
from itertools import combinations
from math import prod


def contradictions(options,parents):
    terms = set().union(*options)
    bad = {x:set() for x in terms}
    for p in parents:
        for x,y in combinations(terms.intersection(p.weights),2):
            if p.weights[x]+p.weights[y]>p.space:
                bad[x].add(y)
                bad[y].add(x)
    return bad


def covers(domains,boxes):
    """Sum of box sizes minus all pair intersections lower bounds union size."""
    singles = sum(prod(map(len,b)) for b in boxes)
    overlap = sum(prod(len(x&y) for x,y in zip(a,b,strict=True))
                  for a,b in combinations(boxes,2))
    return singles-overlap>=prod(map(len,domains))


def discover(options,parents):
    full = {x for p in parents for x,w in p.weights.items() if w>=p.space}
    axes = [i for i,row in enumerate(options) if full.issuperset(row)]
    if not axes or len(axes)==len(options):
        return
    domains = [set(options[i]) for i in axes]
    bad = contradictions(options,parents)
    boxes,proof = [],[]
    for i,row in enumerate(options):
        if i in axes:
            continue
        box = [s.copy() for s in domains]
        for y in sorted(row):
            k = max(range(len(box)),key=lambda k:Fraction(len(box[k]&bad[y]),len(box[k])))
            box[k] &= bad[y]
            if not box[k]:
                break
        else:
            if box not in boxes:
                boxes.append(box)
                proof.append([i,[sorted(s) for s in box]])
    if boxes and covers(domains,boxes):
        return dict(axes=axes,boxes=proof)


def verify(options,parents,mode):
    axes = mode['axes']
    if (not axes or len(set(axes))!=len(axes)
            or any(type(i)!=int or not 0<=i<len(options) for i in axes)):
        raise ValueError('invalid product axes')
    domains = [set(options[i]) for i in axes]
    bad = contradictions(options,parents)
    boxes = []
    for i,parts in mode['boxes']:
        if type(i)!=int or i in axes or not 0<=i<len(options) or len(parts)!=len(axes):
            raise ValueError('invalid blocked row')
        box = [set(s) for s in parts]
        if any(not s or not s<=d for s,d in zip(box,domains)):
            raise ValueError('invalid product subset')
        if any(not any(s<=bad[y] for s in box) for y in options[i]):
            raise ValueError('available choice in blocked row')
        boxes.append(box)
    if not covers(domains,boxes):
        raise ValueError('insufficient coverage')
