"""Run in two stages. Predictions use no reference states. Score the frozen JSON later."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from random import Random
from statistics import median
import json
import sys
from invariant_spaces import Plan

SIZES = (6, 8, 10, 12, 14, 16, 18, 20)
CASES = 48
SEED = 20261212237
LIMIT = 1000
WIDTH = 3


def dataset():
    # Two independently seeded strata. In both, the readout depends syntactically
    # on every wire. No identity/decoder pair, planted solution or label filter.
    for n in SIZES:
        for i in range(CASES):
            rng = Random(SEED+1000*n+i)
            wires = list(range(n))
            rng.shuffle(wires)
            o = wires[0]
            g = [('H', q) for q in rng.sample(wires, n//2)]
            depth = 1 if i < CASES//2 else 4
            for _ in range(depth*n):
                name = rng.choice(('CX', 'CCX', 'CCX', 'X', 'H'))
                if name == 'H' and sum(t[0] == 'H' for t in g) >= 56:
                    name = 'CX'
                g.append((name, *rng.sample(wires, {'X':1,'H':1,'CX':2,'CCX':3}[name])))
            # Build the readout backwards. Every new wire controls a live target.
            read = []
            j = 1
            while j < n:
                t = rng.choice(wires[:j])
                if j+1 < n and rng.randrange(3):
                    read.append(('CCX', wires[j], wires[j+1], t))
                    j += 2
                else:
                    read.append(('CX', wires[j], t))
                    j += 1
            g.extend(reversed(read))
            if rng.randrange(2):
                g.append(('X', o))
            yield n, i, depth, g, o


def fingerprint(g, o):
    return sha256(repr((g, o)).encode()).hexdigest()


def predict():
    results = []
    for n, i, depth, g, o in dataset():
        p = Plan(g, o, width=WIDTH, limit=LIMIT)
        ans = p.forward()
        joint = False
        if ans['label'] == 'UNRESOLVED' and 'promise_label' not in ans:
            joint = True
            ans = p.joint(iterations=10000)
        pred = ans.get('promise_label', ans['label'])
        results.append(dict(n=n, i=i, depth=depth, instance=fingerprint(g, o),
                            pred=pred, interval=list(map(str, ans['interval'])),
                            joint=joint, questions=p.stats['questions'],
                            unexpanded=p.stats['unexpanded']))
    return json.dumps(results, sort_keys=True, separators=(',', ':'))


def dense(g, n, o):
    # Independent dense integer simulation. Squared norm remains <= 2**56.
    import numpy as np
    state = np.zeros([2]*n, dtype=np.int64)
    state.flat[0] = 1
    h = 0
    for name, *qs in g:
        a = [slice(None)]*n
        for q in qs[:-1]:
            a[q] = 1
        a[qs[-1]] = 0
        b = a.copy()
        b[qs[-1]] = 1
        a, b = tuple(a), tuple(b)
        x = state[a].copy()
        if name == 'H':
            h += 1
            state[a] = x+state[b]
            state[b] = x-state[b]
        else:
            state[a] = state[b]
            state[b] = x
    assert h <= 56
    s = state*state
    assert s.sum() == 1 << h
    return F(int(s.take(1, axis=o).sum()), 1 << h)


def score(path):
    from bqp_experiment_v5 import reference
    raw = open(path, 'rb').read()
    print('Prediction SHA256', sha256(raw).hexdigest())
    entries = json.loads(raw)
    assert len(entries) == CASES*len(SIZES)
    results = []
    for row, (n, i, depth, g, o) in zip(entries, dataset()):
        assert (n, i, depth, fingerprint(g, o)) == (row['n'], row['i'], row['depth'], row['instance'])
        p = dense(g, n, o)
        if n <= 10:
            assert p == reference(g, o)[0]
        lo, hi = map(F, row['interval'])
        assert lo <= p <= hi
        label = 'NO' if 3*p <= 1 else 'YES' if 3*p >= 2 else 'GAP'
        called = row['pred'] in ('YES', 'NO')
        if label != 'GAP' and called:
            assert row['pred'] == label
        if row['pred'] == 'GAP':
            assert label == 'GAP'
        results.append((row, p, label, called))
    print('size cases promised solved abstained gap conditional-on-gap exact median-questions capped')
    for key in [*SIZES, 'all', 'depth1', 'depth4']:
        sample = [(r,p,l,c) for r,p,l,c in results
                  if key in (r['n'], 'all', 'depth'+str(r['depth']))]
        a = sum(l != 'GAP' for r,p,l,c in sample)
        b = sum(l != 'GAP' and c for r,p,l,c in sample)
        print(key, len(sample), a, b, a-b, len(sample)-a,
              sum(l == 'GAP' and c for r,p,l,c in sample),
              sum(r['interval'][0] == r['interval'][1] for r,p,l,c in sample),
              median(r['questions'] for r,p,l,c in sample),
              sum(r['unexpanded'] > 0 for r,p,l,c in sample))
    print('Promised label counts',dict(Counter(l for r,p,l,c in results if l != 'GAP')))
    print('All intervals verified. No incorrect promised labels.')


if __name__ == '__main__':
    if sys.argv[1:] == ['predict']:
        print(predict())
    elif len(sys.argv) == 3 and sys.argv[1] == 'score':
        score(sys.argv[2])
    else:
        raise SystemExit('Use predict > blind_predictions.json or score blind_predictions.json')
