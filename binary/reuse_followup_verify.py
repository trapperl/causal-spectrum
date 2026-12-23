"""Replay transfer revisions and the learned cutoff without importing either learner."""
import argparse
from collections import Counter, defaultdict
from itertools import product
import gzip
import json
from pathlib import Path
from random import Random

import numpy as np

DEFAULT = Path(__file__).with_name('reuse-results')
ZERO = dict(next=[[0,0,0]],out=[0])
FAMILIES = ('near','pair','unrelated')


def entries(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            yield json.loads(line)


def key(record):
    return record['seed'],record['index'],record['family']


def read(machine,word):
    state = 0
    for a in word:
        state = machine['next'][state][a]
    return machine['out'][state]


def equal(*rules,gate=None):
    """Exhaust all reachable joint states. With no gate the XOR must be zero."""
    start = (0,)*len(rules)
    visited = {start}
    todo = [start]
    while todo:
        states = todo.pop()
        bits = [m['out'][q] for m,q in zip(rules,states)]
        if gate is None:
            if sum(bits)%2:
                return False
        elif bits[0] != (gate >> (2*bits[1]+bits[2])) & 1:
            return False
        for child in zip(*(m['next'][q] for m,q in zip(rules,states))):
            if child not in visited:
                todo.append(child)
                visited.add(child)
    return True


def remember(blocked,rule,require_new=False):
    # Short signatures only index the lookup. Prove agreement by traversal.
    sig = bytes(read(rule,w) for n in range(4) for w in product(range(3),repeat=n))
    if require_new:
        assert not any(equal(rule,old) for old in blocked[sig])
    blocked[sig].append(rule)


def observed(seed,index,truth,word,stream,reps):
    code = int("1"+''.join(map(str,word)),3)
    rng = Random((code<<48)+(seed<<32)+(index<<8)+stream)
    flips = sum(rng.randrange(10)==0 for _ in range(reps))
    return read(truth,word)^int(flips>reps//2)


def fresh(rng,used,low,high,count):
    result = []
    while len(result)<count:
        length = int(rng.integers(low,high+1))
        w = tuple(rng.integers(3,size=length).tolist())
        if w not in used:
            result.append(w)
            used.add(w)
    return result


def check_candidate(record,candidate,bank):
    seed,index,_ = key(record)
    truth = record['target']
    prior = candidate['rule']
    i,j,gate = candidate['spec']
    assert equal(prior,bank[i],bank[j],gate=gate)
    seen = {tuple(w) for w,_ in candidate['queries']}
    assert len(seen)==len(candidate['queries'])==24
    rng = np.random.default_rng([88606,seed,index])
    valid = fresh(rng,seen,16,22,24)
    assert valid==[tuple(w) for w,_ in record['validation']]
    for seq,bit in candidate['queries']+record['validation']:
        assert observed(seed,index,truth,seq,1,7)==bit
    errors = sum(read(prior,w)!=v for w,v in record['validation'])
    return errors,seen


def check_methods(t,truth,prior,previous=None,already=None):
    """Count every held-out prediction, including open cases using a fallback."""
    seed,index,_ = key(t)
    routing = previous is None
    used = set() if already is None else set(already)
    rng = np.random.default_rng([88608,seed,index])
    screen = fresh(rng,used,12,30,128)
    validate = fresh(rng,used,38,54,48)
    if not routing:
        for m in previous['methods'].values():
            used.update(tuple(w) for w,y in m['queries'])
        for section in ('audit','validation','test'):
            used.update(tuple(row[0]) for row in previous[section])
    assert set(t['methods'])=={'warm','cold'}
    for m in t['methods'].values():
        used.update(tuple(w) for w,y in m['queries'])
    test = fresh(rng,used,65,88,128)
    actual = [read(truth,w) for w in test]
    assert [[list(w),y] for w,y in zip(test,actual)]==t['test']
    old_right = sum(read(prior,w)==y for w,y in zip(test,actual))
    results = {}
    for mode,m in t['methods'].items():
        start = prior if mode=='warm' else ZERO
        initial = 48 if routing or mode=='warm' else 0
        records = {tuple(w):y for w,y in m['queries']}
        assert len(records)==len(m['queries'])<=512-initial
        for w,y in records.items():
            assert y==observed(seed,index,truth,w,11,21)
        status = 'open' if m['patch'] is None else ('same' if m['patch']==ZERO else 'changed')
        assert m['status']==status
        assert equal(m['rule'],start,m['patch'] or ZERO)
        if status!='open':
            assert all(records[w]==read(m['rule'],w) for w in screen)
        if status=='changed':
            assert sum(records[w]!=read(m['rule'],w) for w in validate)<=3
        exact = equal(truth,m['rule'])
        right = sum(read(m['rule'],w)==y for w,y in zip(test,actual))
        accepted = status!='open'
        metrics = dict(n=1,exact=int(exact),accepted=int(accepted),
                       accepted_exact=int(accepted and exact),
                       wrong_accept=int(accepted and not exact),tests=len(test),
                       correct=right,queries=initial+len(records),
                       readings=initial*7+len(records)*21)
        if routing:
            metrics['warm'] = int(mode=='warm')
        else:
            assert exact==m['exact']==(m['witness'] is None)
            if not exact:
                assert read(truth,m['witness'])!=read(m['rule'],m['witness'])
            assert right==m['correct']
            metrics.update(changed=int(status=='changed'),
                           changed_exact=int(status=='changed' and exact),
                           prior_correct=old_right)
        assert metrics==t['counts'][mode]
        results[mode] = metrics
    return results


def verify(out):
    if not __debug__:
        raise ValueError('Run without -O to enable verification')
    entries_bank = json.loads((DEFAULT/'bank.json').read_text())['entries']
    bank = [e['rule'] for e in entries_bank if len(e['worlds'])>=2]
    blocked = defaultdict(list)
    for e in entries_bank:
        r = e['rule']
        remember(blocked,r)
        remember(blocked,dict(next=r['next'],out=[1-y for y in r['out']]))
    remember(blocked,ZERO)
    remember(blocked,dict(next=ZERO['next'],out=[1]))
    original = {}
    for seed in range(61,66):
        for t in entries(out/f'traces-{seed}.jsonl.gz'):
            if t['target'] is not None:
                remember(blocked,t['target'])
            if t['family'] in FAMILIES:
                assert key(t) not in original and t['seed']==seed
                original[key(t)] = t
    assert len(original)==300
    totals = defaultdict(lambda:defaultdict(Counter))
    # The score at cutoff -1 uses only cold. Each increase switches one
    # bucket of original validation losses to warm, using actual outcomes.
    cold_total = 0
    deltas = Counter()
    for t in entries(out/'revised.jsonl.gz'):
        past = original.pop(key(t))
        candidate = past['methods']['reuse']
        misses,_ = check_candidate(past,candidate,bank)
        assert misses==candidate['misses']
        counts = check_methods(t,past['target'],candidate['rule'],previous=past)
        cold_total += counts['cold']['correct']
        deltas[misses] += counts['warm']['correct']-counts['cold']['correct']
        for method,row in counts.items():
            totals[t['family']][method].update(row)
    assert not original
    assert totals==json.loads((out/'revision.json').read_text())
    print('Verified 300 revisions, 600 rules and 76,800 forecasts.',flush=True)
    scores = [cold_total]
    for k in range(25):
        scores.append(scores[-1]+deltas[k])
    limit = scores.index(max(scores))-1
    saved = json.loads((out/'routing.json').read_text())
    assert saved['cutoff']==limit and saved['training_scores']==scores

    totals = defaultdict(lambda:defaultdict(Counter))
    contexts = Counter()
    ids = set()
    for t in entries(out/'routing.jsonl.gz'):
        seed,index,family = key(t)
        assert key(t) not in ids
        ids.add(key(t))
        contexts[seed,family] += 1
        # The new behavior must differ from every previous target, bank
        # entry and its complement, and earlier targets in this batch.
        remember(blocked,t['target'],require_new=True)
        misses,seen = check_candidate(t,t['candidate'],bank)
        decision = 'warm' if misses<=limit else 'cold'
        assert misses==t['misses'] and decision==t['decision']
        counts = check_methods(t,t['target'],t['candidate']['rule'],already=seen)
        counts['learned'] = counts[decision]
        assert counts==t['counts']
        for method,row in counts.items():
            totals[family][method].update(row)
            totals['all'][method].update(row)
    assert contexts=={(s,f):20 for s in range(71,76) for f in FAMILIES}
    assert totals==saved['totals']
    print('Verified cutoff',limit,'and 300 disjoint routing tasks with 76,800 forecasts.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=DEFAULT)
    verify(parser.parse_args().out)
