"""Audit requests against hidden physical contexts and verify the edited 11 bits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from evidence_inputs import matched, histories
from evidence_policy import decide, schedule
from evidence_experience import apply
from evidence_train import DEFAULT
from evidence_world import panel, paid, table
from logic_rules import load
from recovery_model import codes
from recovery_train import checkpoint
from sense_memory import readout, remember
from sense_world import SEEDS, channels, targets


def act(model, policy, memory, visible, potential, mode):
    """Only the environment has the bank of unrequested readings."""
    prior = codes(model,memory)
    choices = []
    log = np.full((len(memory),9),-1,np.int8)
    resolved = []
    for i,(code,bits) in enumerate(zip(prior,visible.tolist(),strict=True)):
        counts = [0]*len(policy['table'][0])
        def observe(j):
            k = counts[j]
            counts[j] += 1
            return potential[i,j,k]
        if mode=='empirical':
            dest,known,requests = apply(policy['empirical'],int(code),bits,observe)
        else:
            dest,known,requests = decide(policy,int(code),bits,observe,mode)
        choices.append(dest)
        resolved.append(known)
        for k,(j,v) in enumerate(requests):
            log[i,k] = 2*j+v
    return np.asarray(policy['memory'],np.uint8)[choices],log,np.array(resolved)


def physical_candidates(seed, visible):
    values = table(seed)
    return ((visible[:,None,:]<0) | (visible[:,None,:]==values[None,:,:])).all(2)


def score(seed,model,original,reference,f,visible,after,log,resolved):
    # An evaluator using physical sensor functions. No hidden keys are used by act.
    viable = physical_candidates(seed,visible)
    ambiguous = viable.sum(1)>1
    used = log>=0
    requests = used.sum(1)
    asked = requests>0
    measurement = table(seed)
    distinct = np.zeros(len(log),bool)
    for k in range(len(measurement)):
        for j in range(k):
            diff = measurement[k] != measurement[j]
            distinct |= viable[:,k] & viable[:,j] & diff[log[:,0]//2] & asked
    before = (original==reference).all(1)
    exact = (after==reference).all(1)
    prior = codes(model,original)
    ref_codes = codes(model,reference)
    # Relate internal orientations to the eight physical states via evaluator only.
    mapping = {}
    for code,row in zip(ref_codes,f,strict=True):
        v = int(row @ [4,2,1])
        assert mapping.setdefault(int(code),v)==v
    assert len(mapping)==8
    fits = viable[np.arange(len(f)),[mapping[int(k)] for k in prior]]
    # Forecast after continuing without any verification signals.
    rng = np.random.default_rng([88020,seed])
    more = np.zeros((len(f),16,9),np.uint8)
    touch = channels(seed)['touch']
    more[:,:,touch] = rng.integers(1,3,(len(f),16,3),dtype=np.uint8)
    later = remember(model,more,after)
    true = f.copy()
    true[:,2] ^= ((more[:,:,touch[0]]==2).sum(1)%2).astype(np.uint8)
    both = (readout(model,later)==targets(true)).all(1)
    return dict(n=len(f),accurate_before=int(before.sum()),correct=int(exact.sum()),
                corrected=int((~before & exact).sum()),damaged=int((before & ~exact).sum()),
                consistent=int(fits.sum()),consistent_wrong=int((fits & ~before).sum()),
                consistent_wrong_fixed=int((fits & ~before & exact).sum()),
                ambiguous=int(ambiguous.sum()),asked_ambiguous=int((ambiguous & asked).sum()),
                asked_unambiguous=int((~ambiguous & asked).sum()),
                consistent_ambiguous=int((fits & ambiguous).sum()),
                consistent_unique=int((fits & ~ambiguous).sum()),
                asked_consistent_unique=int((fits & ~ambiguous & asked).sum()),
                asked_consistent_ambiguous=int((fits & ambiguous & asked).sum()),
                asked_prior_right=int((before & asked).sum()),
                asked_prior_wrong=int((~before & asked).sum()),
                informative_first=int(distinct.sum()),asked=int(asked.sum()),
                unresolved=int((~resolved).sum()),reads=int(used.sum()),
                counts=np.bincount(requests,minlength=10).tolist(),
                both_after_16=int(both.sum()))


def job(args):
    seed,out = args
    m = checkpoint(seed)
    policy = load(out/f'{seed}.json')
    results,archive = {},{}
    def test(label, prior, reference, f, visible, potential, mode='active',p=policy):
        result,requests,known = act(m,p,prior,visible,potential,mode)
        results[label] = score(seed,m,prior,reference,f,visible,result,requests,known)
        archive[label+'_after'] = codes(m,result)
        archive[label+'_reads'] = requests
        archive[label+'_answered'] = known
        return requests
    # Each matched pair starts with identical memory. One twin's world is inverted.
    data = matched(seed)
    n = len(data['memory'])
    old = np.tile(data['memory'],(2,1))
    ref = np.vstack([data['memory'],data['flipped']])
    f = np.vstack([data['factors'],1-data['factors']])
    # Same gate in both twins. Only its measurement can differ.
    visible = np.vstack([panel(seed,part,20) for part in np.split(f,2)])
    potential = paid(seed,f,21)
    archive.update(paired_panel=visible,paired_memory=codes(m,old),paired_factors=f)
    same = (visible[:n]==visible[n:]).all(1)
    for mode in ('active','passive','repeat','once','always','empirical'):
        log = test('paired_'+mode,old,ref,f,visible,potential,mode)
        if mode=='active':
            np.testing.assert_array_equal(log[:n,0][same]//2,log[n:,0][same]//2)
    test('paired_perfect',old,ref,f,visible,paid(seed,f,21,noise=0))
    high = dict(policy,actions=schedule(policy['hits'],policy['misses'],loss=1000))
    test('paired_high_loss',old,ref,f,visible,potential,p=high)
    stuck = paid(seed,f,21,stuck=True)
    test('paired_stuck',old,ref,f,visible,stuck)
    test('paired_stuck_single',old,ref,f,visible,stuck,'single_source')
    # The rules assumed a trusted starting panel. Violate that assumption.
    faulty = visible.copy()
    rows,cols = np.where(faulty[:,3:]>=0)
    flips = np.random.default_rng([88021,seed]).integers(100,size=len(f))<10
    faulty[rows,3+cols] ^= flips
    test('paired_panel_errors',old,ref,f,faulty,potential)
    # Never-used combinations of visible sensors. Two pairwise readings
    # still leave at most two states, the gates may distinguish them.
    transfer = visible.copy()
    rng = np.random.default_rng([88022,seed])
    drop = rng.integers(3,size=n)
    present = (transfer[:n,3:]>=0).argmax(1)
    add = 3+(present+rng.integers(1,6,size=n))%6
    all_bits = table(seed)[f @ [4,2,1]]
    rows = np.arange(len(f))
    transfer[rows,np.tile(drop,2)] = -1
    dest = rows,np.tile(add,2)
    transfer[dest] = all_bits[dest]
    archive['new_panel'] = transfer
    for mode in ('active','empirical'):
        test('new_'+mode,old,ref,f,transfer,potential,mode)
    # Replay the previous benchmark at check 48. Only the same three pair
    # comparisons are initially available, now measured exactly at a fixed state.
    previous = histories(seed)
    f,ref = previous['factors'],previous['reference']
    visible = panel(seed,f,30)
    visible[:,3:] = -1
    potential = paid(seed,f,31)
    archive.update(old_panel=visible,old_factors=f)
    for case in ('clean','tap','double'):
        old = previous[case]
        archive[case+'_memory'] = codes(m,old)
        for mode in ('active','repeat'):
            test(case+'_'+mode,old,ref,f,visible,potential,mode)
        test(case+'_high_loss',old,ref,f,visible,potential,p=high)
    test('double_perfect',previous['double'],ref,f,visible,paid(seed,f,31,noise=0))
    np.savez_compressed(out/f'traces-{seed}.npz',**archive)
    return results


def bench(out,workers):
    with ProcessPoolExecutor(workers) as pool:
        by_seed = dict(zip(SEEDS,pool.map(job,[(seed,out) for seed in SEEDS])))
    totals = {}
    for label in by_seed[SEEDS[0]]:
        rows = [result[label] for result in by_seed.values()]
        totals[label] = {k:np.sum([r[k] for r in rows],axis=0).tolist() for k in rows[0]}
        t = totals[label]
        print(label,'right',t['correct'],'harmed',t['damaged'],'asked',t['asked'],
              'reads',t['reads'],'unresolved',t['unresolved'],'fixed consistent',t['consistent_wrong_fixed'])
    details = {k:{name:{j:v[j] for j in ('correct','damaged','asked','reads')}
                  for name,v in d.items()} for k,d in by_seed.items()}
    (out/'evidence.json').write_text(json.dumps(dict(totals=totals,worlds=details),
                                               indent=2,sort_keys=True)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=2)
    args = p.parse_args()
    bench(args.out,args.workers)
