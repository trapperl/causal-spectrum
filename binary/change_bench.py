"""Test delayed reconstruction, matched surprises and an indistinguishable fault."""
import argparse
import json
from pathlib import Path

import numpy as np

from change_metrics import score,merge
from change_policy import current,evidence,predict
from change_train import DEFAULT
from change_world import observe,pending,trajectory
from defer_bench import rollout
from defer_policy import context
from logic_rules import load
from recovery_train import checkpoint
from recovery_verify import key
from sense_world import SEEDS


def twin_test(seed,d,k,policy,results,audit):
    """Two different pasts, one ending. Hold noise and the proposal fixed."""
    pair,first = d['pair'],d['first']
    ctx = context(seed,policy['unit'])
    before = np.arange(16)<k[:,None]
    opposite = np.broadcast_to((first!=pair[:,1])[:,None],before.shape)
    stable = observe(seed,pair,opposite,74)
    changed = observe(seed,pair,opposite^before,74)
    np.testing.assert_array_equal(stable[~before],changed[~before])
    np.testing.assert_array_equal(stable[:,:,:,:2],changed[:,:,:,:2])
    support = np.stack([evidence(ctx,pair,first,reports) for reports in (stable,changed)])
    truth = np.repeat([2,1],len(pair))
    choices = []
    for label,early in [('recent',0),('one',1),('two',2),('full',14)]:
        mask = (np.arange(16)<early) | (np.arange(16)>=14)
        r = predict(support.reshape(-1,16),policy,mask)
        results['twins_'+label] = score(truth,r['choice'])
        choices.append(r['choice'].reshape(2,-1))
        # Force a choice ONLY between the two possible histories in this control.
        forced = 1+r['scores'][:,1:3].argmax(1)
        results['two_way_'+label] = score(truth,forced)
        if early==0:
            np.testing.assert_array_equal(r['scores'][:len(pair)],r['scores'][len(pair):])
            assert r['ambiguous'].all() and (forced==truth).sum()==len(pair)
    decisions = np.stack(choices,axis=2)
    audit['both_twins_correct'] = int((decisions[:,:,3]==np.array([[2],[1]])).all(0).sum())
    return dict(twin_support=support,twin_choice=decisions)


def endpoints(support,width):
    """Simple competing rule. Vote separately on the first and last windows."""
    wrong_start = (support[:,:width].sum(1)<0).astype(int)
    wrong_end = (support[:,-width:].sum(1)<0).astype(int)
    return 2*wrong_start + (wrong_start^wrong_end)


def run(seed,out,policy):
    d = pending(seed)
    pair,first = d['pair'],d['first']
    reports,tapes,k,gold = trajectory(d,seed,73)
    support = evidence(context(seed,policy['unit']),pair,first,reports)
    r = predict(support,policy)
    choice = r['choice']
    results = dict(main=score(gold,choice),forced=score(gold,r['forced']))
    for width in (1,2,3,4):
        results['vote_'+str(width)] = score(gold,endpoints(support,width))
    for unit,params in policy['fits'].items():
        s = evidence(context(seed,unit),pair,first,reports)
        pred = predict(s,dict(policy,**params))
        results[unit] = score(gold,pred['choice'])
        results[unit+'_forced'] = score(gold,pred['forced'])
    shuffled = np.random.default_rng([88303,seed]).permuted(support,axis=1)
    control = predict(shuffled,policy)
    results['shuffled'] = score(gold,control['choice'])
    results['shuffled_forced'] = score(gold,control['forced'])
    flip = gold%2==1
    right = (choice==gold) & flip
    error = np.abs(r['estimate']-k)
    # Reproduce the exact same bits by leaving the world fixed and reversing
    # every measurement from the boundary onward. Keep this outside training.
    still = np.broadcast_to((d['truth']==pair[:,1])[:,None],tapes.shape)
    fault = observe(seed,pair,still,73)
    fault[:,:,:,2] ^= ((np.arange(16)>=k[:,None]) & flip[:,None])[:,:,None]
    np.testing.assert_array_equal(reports,fault)
    results['fault_instead'] = score(gold[flip]-1,choice[flip])
    # Write back the inferred *current* state and run the original model.
    answer = current(first,pair,choice)
    physical = np.argsort(key(seed)[1])[d['truth']] ^ (7*flip)
    factors = ((physical[:,None] & [4,2,1])>0).astype(np.uint8)
    after16 = rollout(checkpoint(seed),seed,factors,answer)
    audit = dict(changed=int(flip.sum()),correct_changed=int(right.sum()),
                 exact_k=int((right & (error==0)).sum()),within_one=int((right & (error<=1)).sum()),
                 after16=after16,initial_wrong=int((first!=d['truth']).sum()),
                 initial_ties=int((d['margin']==0).sum()))
    twins = twin_test(seed,d,k,policy,results,audit)
    np.savez_compressed(out/f'traces-{seed}.npz',**d,reports=reports,k=k,gold=gold,
                        support=support,choice=choice,estimate=r['estimate'],gap=r['gap'],
                        forced=r['forced'],answer=answer,**twins)
    return results,audit


def bench(out):
    policy = load(out/'policy.json')
    totals,worlds,checks = {},{},{}
    for seed in SEEDS:
        results,audit = run(seed,out,policy)
        worlds[seed] = dict(main=results['main'],twins_full=results['twins_full'],audit=audit)
        for name,r in results.items():
            merge(totals.setdefault(name,{}),r)
        for name,value in audit.items():
            checks[name] = checks.get(name,0)+value
    for name,v in totals.items():
        print(name,*(v[k] for k in ('n','correct','wrong','withheld','present_correct')))
    print(checks)
    (out/'change.json').write_text(json.dumps(dict(totals=totals,worlds=worlds,audit=checks),
                                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    bench(p.parse_args().out)
