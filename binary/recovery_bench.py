"""Blind online replay followed by paired scoring of actual recurrent states."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np

from logic_rules import load
from recovery_metrics import summary, merge
from recovery_model import codes, run, states
from recovery_train import checkpoint, DEFAULT, inputs
from recovery_world import make_stream, wiring
from sense_memory import readout, remember
from sense_world import SEEDS, channels, targets

WINDOW = 48


def tone_probe(data, seed, both=False):
    """Replay the last true tone at the hidden tick, corrupting the observed repeat."""
    d = data.copy()
    d['clean'] = data['clean'].copy()
    d['damaged'] = data['damaged' if both else 'clean'].copy()
    pos = np.arange(len(d['when'])), d['when'], channels(seed)['audio'][0]
    tone = d['truth'][pos[0],pos[1],1]
    d['clean'][pos] = 1 + tone
    d['damaged'][pos] = 2 - tone
    return d


def audit(seed, model, policy, data):
    """Only the evaluator knows which wiring generated the observations."""
    base = codes(model,states(model,data['initial'],data['clean']))
    v,a,t = np.moveaxis(data['truth'],-1,0)
    keep = []
    for j, (mask,invert) in enumerate(wiring(seed)):
        table = np.array(policy['tables'][j])
        if mask == 0:
            assert (table == -1).all()
        else:
            np.testing.assert_array_equal(table[base],{6:v^a,5:v^t,3:a^t}[mask] ^ invert)
            keep.append(j)
    return keep


def score(seed, model, data, clean, pair, policy):
    ref = states(model,data['initial'],data['clean'])
    good, good_action, _ = clean
    trial, action, _ = pair
    when = data['when']
    row = np.arange(len(when))
    times = row[:,None],when[:,None]+np.arange(WINDOW)
    final = row,when+WINDOW-1
    # Check causality before the hidden intervention.
    before = np.arange(trial.shape[1])[None,:] < when[:,None]
    assert np.array_equal(trial[before],good[before])
    np.testing.assert_array_equal(readout(model,ref[final]),targets(data['truth'][final]))
    # Time zero is just after the bad tap and before receiving the next check.
    x0 = remember(model,data['damaged'][row,when][:,None],trial[row,when-1])
    start = (x0 == ref[row,when]).all(1)
    now = (trial[times] == ref[times]).all(2)
    ok = np.column_stack([start,now])
    pristine = (good == ref).all(-1)
    alarms = action[times] >= 0
    fired = alarms.any(1)
    correct_first = now[row,alarms.argmax(1)] & fired
    # True memory matters even if two output errors happen to cancel.
    aliases = (np.array(policy['tables']).T[codes(model,trial[final])] ==
               np.array(policy['tables']).T[codes(model,ref[final])]).all(1)
    # Only the repaired model state survives for another 16 ordinary steps.
    rng = np.random.default_rng([87991,seed])
    tail = np.zeros((len(row),16,model['channels']),np.uint8)
    pads = channels(seed)['touch']
    tail[:,:,pads] = rng.integers(1,3,size=(len(row),16,3),dtype=np.uint8)
    future = data['truth'][final].copy()
    future[:,2] ^= ((tail[:,:,pads[0]]==2).sum(1)%2).astype(np.uint8)
    later = remember(model,tail,trial[final])
    later_ref = remember(model,tail,ref[final])
    np.testing.assert_array_equal(readout(model,later_ref),targets(future))
    forecasts = (readout(model,later) == targets(future)).all(1)
    clean_ok = np.column_stack([np.ones(len(row),bool),pristine])
    return dict(
        episodes=len(row), already_right=int(start.sum()),
        preexisting_error=int((~pristine[row,when-1]).sum()),
        recovered=summary(ok[~start]), clean=summary(clean_ok),
        clean_alarms=int((good_action>=0).any(1).sum()),
        first_alarm=np.bincount(1+alarms[fired].argmax(1),minlength=WINDOW+1).tolist(),
        first_edit_right=int(correct_first.sum()),
        correct_at_end=int(now[:,-1].sum()),
        wrong_equivalent=int((~now[:,-1] & aliases).sum()),
        correct_after_tail=int((later==later_ref).all(1).sum()),
        both_forecasts_after_tail=int(forecasts.sum()))


def combine(a,b):
    result = {}
    for key, value in b.items():
        if key in ('recovered','clean'):
            result[key] = merge(a.get(key,{}),value)
        elif type(value) is list:
            result[key] = (np.array(a.get(key,0))+value).tolist()
        else:
            result[key] = a.get(key,0)+value
    return result


def experiment(job):
    out,seed,split = job
    model = checkpoint(seed)
    learned = load(out/f'{seed}.json')
    nearest = dict(learned,nearest=True)
    data = make_stream(seed,split)
    retained = audit(seed,model,learned,data)
    scores, arrays = {}, {}
    def record(name,policy,d):
        clean = run(model,policy,*inputs(d))
        trial = run(model,policy,*inputs(d,'damaged'))
        scores[name] = score(seed,model,d,clean,trial,learned)
        if name in ('original','nearest'):
            for label,result in [('clean',clean),('damaged',trial)]:
                arrays[name+'_'+label] = codes(model,result[0])
                arrays[name+'_'+label+'_alarms'] = result[1]
    record('original',learned,data)
    record('nearest',nearest,data)
    record('no_checks',dict(learned,tables=[[-1]*8 for _ in learned['tables']]),data)
    if split == 'long':
        record('quick',dict(nearest,threshold=1),data)
        record('tone_only',nearest,tone_probe(data,seed))
        record('two_errors',nearest,tone_probe(data,seed,both=True))
        for level in (0,25,50):
            record(f'noise_{level}',nearest,make_stream(seed,split,noise=level))
    np.savez_compressed(out/f'{split}-{seed}.npz',**arrays)
    detail = {k:dict(end=v['correct_at_end'],clean_harmed=v['clean']['ever_wrong'],
                     median=quantile(v['recovered'],50)) for k,v in scores.items()}
    return scores, dict(sensors=retained,threshold=learned['threshold'],scores=detail)


def quantile(row,percent,measure='stable'):
    hits = np.flatnonzero(np.cumsum(row[measure])*100 >= row['n']*percent)
    return int(hits[0]) if len(hits) else None


def bench(out, workers):
    report = {}
    with ProcessPoolExecutor(workers) as pool:
        for split in ('challenge','long'):
            totals,worlds = {}, {}
            for seed,(scores,detail) in zip(SEEDS,pool.map(experiment,[(out,s,split) for s in SEEDS])):
                worlds[str(seed)] = detail
                for k,v in scores.items():
                    totals[k] = combine(totals.get(k,{}),v)
            report[split] = dict(totals=totals,worlds=worlds)
            for k,r in totals.items():
                v = r['recovered']
                print(split,k,'pre,already,wrong at 0',r['preexisting_error'],r['already_right'],v['n'],
                      'first/stable median,p90',quantile(v,50,'first'),quantile(v,50),quantile(v,90),
                      'final,alias,ever,relapse',r['correct_at_end'],r['wrong_equivalent'],
                      sum(v['first']),v['relapsed'],'clean harm',r['clean']['ever_wrong'],flush=True)
    (out/'recovery.json').write_text(json.dumps(report,sort_keys=True,indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=2)
    args = p.parse_args()
    bench(args.out,args.workers)
