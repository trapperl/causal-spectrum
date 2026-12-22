"""Audit the active experiment using NumPy and the archived trees and traces."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .active_audit import audit
from .active_experiment import (FAMILIES, VARIANTS, digest, evaluate, policies,
                                select_schedule, streams)
from .active_policy import THRESHOLD
from .active_revisit import deferred, evaluate as revisit, generate as new_measurements
from .active_world import B_LEVELS, COUNTS, LEVELS, read, triplet
from .model import JEPA
from .train import SEEDS


def check_split(rows, split):
    expected = [(s,d,k,noise) for s in SEEDS for d in range(4)
                for k in COUNTS[split] for noise in LEVELS]
    assert [(r['seed'],r['display'],r['k'],r['sigma_a']) for r in rows] == expected
    for j in range(0,len(rows),3):
        assert sorted(r['sigma_b'] for r in rows[j:j+3]) == list(B_LEVELS)
    for row in rows:
        assert row['split'] == split
        for name in ('a_smooth','a_discrete','b_smooth','b_discrete'):
            checks = row[name]
            assert [r['views'] for r in checks] == ([1,2,4,8] if name[0]=='a' else [1,2,4])
            last = None
            for obs in checks:
                assert all(np.isfinite(x) for x in obs.values())
                assert obs['strength']==min(obs['gap'],obs['separation'])
                assert obs['delta']==(0. if last is None else obs['strength']-last)
                assert 0 <= obs['drift'] <= 1
                last = obs['strength']


def audit_trace(row, family, decision):
    """Independently reconstruct requested checkpoints, setup cost and first pass."""
    x, y = streams(row, family)
    a, b = decision['a'], decision['b']
    cost = a+b+int(b>0)
    assert a in x and (b==0 or b in y) and cost==decision['cost']<=8
    trace = decision['trace']
    expected = [('a', t) for t in x if t<=a]+[('b', t) for t in y if t<=b]
    assert [(s,t) for s,t,_ in trace] == expected
    for i, (s,t,action) in enumerate(trace):
        obs = (x if s=='a' else y)[t]
        if i < len(trace)-1:
            assert obs['strength'] < THRESHOLD
            assert action == ('repeat' if s==trace[i+1][0] else 'switch')
        elif obs['strength'] >= THRESHOLD:
            assert action=='commit' and decision['decision']==obs['proposed']
        else:
            assert action=='pause' and decision['decision'] is None
    truth = row['k'] if family!='continuous' else None
    assert family==decision['family'] and decision['truth']==truth
    if decision['decision'] is not None:
        correct = (decision['decision']==truth and family==('hidden' if b else 'direct'))
        assert decision['outcome']==('correct' if correct else 'wrong')
    else:
        assert decision['outcome']=='unresolved'
    assert not decision['premature'] or (decision['early'] and decision['missed'])


def verify(folder):
    report = json.loads((folder/'active.json').read_text())
    train = read(folder, 'fit')
    test = read(folder, 'test')
    check_split(train, 'fit')
    check_split(test, 'test')
    assert report['threshold']==THRESHOLD
    assert report['fit']['digest']==digest(train) and report['test_digest']==digest(test)
    assert set(COUNTS['fit']).isdisjoint(COUNTS['test'])
    pairs = [streams(row,f) for row in train for f in FAMILIES]
    assert report['fit']['schedules']==select_schedule(pairs)
    models = policies(folder)
    for name, policy in models.items():
        if name in VARIANTS:
            assert (policy.price,policy.dynamic)==VARIANTS[name]
        outcomes,summary = evaluate(test,policy)
        assert summary==report['policies'][name]
        assert outcomes==json.loads((folder/'decisions'/f'{name}.json').read_text())
        for i, result in enumerate(outcomes):
            audit_trace(test[i//3], FAMILIES[i%3], result)
        assert len(outcomes)==540
    print('Verified',len(models)*540,'decisions, paired A traces, costs and summaries.')
    assert audit(folder)==json.loads((folder/'audit.json').read_text())
    pauses = deferred(test,models['learned'])
    result = json.loads((folder/'revisit.json').read_text())
    counts = Counter(r['family'] for r in result['records'])
    for f in FAMILIES:
        assert counts[f]==report['policies']['learned'][f]['unresolved']
    cache = folder/'revisit-cache.json'
    if cache.exists():
        assert revisit(pauses,json.loads(cache.read_text())['panels']) == result
    else:
        panels = {}
        for r in result['records']:
            key = r['seed'], r['display'], r['k'], LEVELS.index(r['sigma_a'])
            panel = panels.setdefault(key, {})
            for s, sensor in zip(('a','b'), ('direct','hidden')):
                if r[s] is not None:
                    name = s+('_discrete' if r['family']==sensor else '_smooth')
                    assert panel.setdefault(name,r[s])==r[s]
        assert revisit(pauses,[dict(case=c,readings=v) for c,v in panels.items()])==result
    print('Checked all',sum(counts.values()),'clearer follow-ups separately.')
    return train,test,result


def reproduce(switches, train, test, result):
    seed = SEEDS[0]
    teacher = JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
    for row in (train[0],test[0]):
        current = triplet(teacher,seed,0,row['split'],row['k'],0)
        for name in ('a_smooth','a_discrete','b_smooth','b_discrete'):
            for a,b in zip(current[name],row[name]):
                assert a.keys()==b.keys()
                np.testing.assert_allclose([a[k] for k in a],[b[k] for k in a],atol=1e-6)
    example = result['records'][0]
    seed,display,k = (example[key] for key in ('seed','display','k'))
    key = (seed,display,k,LEVELS.index(example['sigma_a']))
    fresh = new_measurements((switches,seed,display,[(key,[example['family']])]))[0]['readings']
    for s, sensor in zip(('a','b'), ('direct','hidden')):
        if example[s] is not None:
            obs = fresh[s+('_discrete' if example['family']==sensor else '_smooth')]
            assert obs['proposed']==example[s]['proposed']
            assert np.isclose(obs['strength'],example[s]['strength'],atol=1e-6)
    print('Reproduced 28 spectral checkpoints plus one deferred case from frozen weights.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/active'))
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--skip-encoder', action='store_true')
    args = parser.parse_args()
    saved = verify(args.out)
    if not args.skip_encoder:
        reproduce(args.switches,*saved)


if __name__ == '__main__':
    main()
