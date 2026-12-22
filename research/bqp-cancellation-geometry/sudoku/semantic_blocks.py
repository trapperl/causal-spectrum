"""Refine the incidence description by finding the finest Cartesian factors."""
from collections import Counter
from itertools import product, islice
from math import prod
import json
import sys

from .alphabets import normalize, compile_tables, verify_encoding, valid
from .invent_engine import decide


def factors(scope,rows):
    """Return nonempty relation factors and minimal missing partial assignments."""
    if not rows:
        raise ValueError('factorization requires nonempty input')
    parts = [(i,) for i in range(len(scope))]
    source = set(rows)
    trace = []
    while True:
        projections = [tuple(sorted({tuple(t[j] for j in group) for t in source}))
                       for group in parts]
        if prod(map(len,projections))==len(source):
            return [(tuple(scope[j] for j in g),r) for g,r in zip(parts,projections)],trace
        # Each candidate is distinct. Inspect at most one beyond the number of rows.
        for combination in islice(product(*projections),len(source)+1):
            candidate = [0]*len(scope)
            for group,values in zip(parts,combination):
                for j,x in zip(group,values):
                    candidate[j] = x
            if tuple(candidate) not in source:
                break
        else:
            raise ArithmeticError('no missing combination')
        # Project to a minimal reason for rejection. Every exact decomposition
        # must keep these coordinates together.
        reason = set(range(len(scope)))
        for j in range(len(scope)):
            rest = reason-{j}
            if not any(all(row[k]==candidate[k] for k in rest) for row in source):
                reason = rest
        trace.append(tuple((scope[j],candidate[j]) for j in sorted(reason)))
        touched = [g for g in parts if not reason.isdisjoint(g)]
        if len(touched)<2:
            raise ArithmeticError('no refinement')
        parts = sorted([g for g in parts if g not in touched]+
                       [tuple(sorted(j for g in touched for j in g))])


def expose(sizes,data):
    """Remove free factors and project private columns with a reverse witness."""
    stats = Counter()
    records = []
    while True:
        split = []
        for scope,rows in data:
            pieces,reasons = factors(scope,rows)
            stats['reasons'] += len(reasons)
            stats['splits'] += max(0,len(pieces)-1)
            for ids,choices in pieces:
                if len(ids)==1 and len(choices)==sizes[ids[0]]:
                    stats['free'] += 1
                else:
                    split.append((ids,choices))
        freq = Counter(i for ids,_ in split for i in ids)
        data = []
        progress = False
        for ids,choices in split:
            keep = tuple(i for i in ids if freq[i]>1)
            if len(keep)==len(ids):
                data.append((ids,choices))
                continue
            progress = True
            stats['private'] += len(ids)-len(keep)
            idx = [ids.index(i) for i in keep]
            witness = {}
            for row in choices:
                witness.setdefault(tuple(row[i] for i in idx),row)
            records.append((ids,keep,witness))
            if keep:
                data.append((keep,tuple(sorted(witness))))
        if not progress:
            break
    def restore(x):
        out = list(x)
        for ids,keep,witness in reversed(records):
            row = witness[tuple(out[i] for i in keep)]
            for j,v in zip(ids,row):
                out[j] = v
        return tuple(out)
    return tuple(data),restore,dict(stats)


def semantic(sizes,tables):
    sizes,data = normalize(sizes,tables)
    if any(not rows for _,rows in data):
        return dict(status='unsat',answer=None)
    exposed,restore,stats = expose(sizes,data)
    enc = compile_tables(sizes,exposed)
    if not verify_encoding(sizes,exposed,enc):
        raise ArithmeticError('alphabet verification failed')
    result = decide(enc.sizes,enc.tables)
    if result['status']=='sat':
        result['answer'] = restore(enc.decode(result['answer']))
        if not valid(sizes,data,result['answer']):
            raise ArithmeticError('failed original table check')
    return dict(**result,structure=stats,alphabet_sizes=enc.sizes)


if __name__=='__main__':
    request = json.load(sys.stdin)
    print(json.dumps(semantic(request['sizes'],request['relations'])))
