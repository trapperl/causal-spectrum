"""Blind forecasts, matched changes, missing senses, memory interventions and noise."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from logic_rules import load
from sense_bytes import encode
from sense_memory import remember, readout, predict, programs
from sense_pairs import summarize
from sense_world import SEEDS, channels, make, make_raw, raw_layout, targets

TESTS = ('fresh','long','challenge')
LABELS = ('selector','parity')


def metrics(y, pred):
    report = {}
    assert pred.shape == y.shape and np.isin(pred,[-1,0,1]).all()
    for col, name in enumerate(LABELS):
        p, truth = pred[:,col], y[:,col]
        correct = int((p == truth).sum())
        unanswered = int((p < 0).sum())
        report[name] = dict(n=len(p), correct=correct, withheld=unanswered,
                            wrong=len(p)-correct-unanswered,
                            forced_zero_correct=int((np.maximum(p,0) == truth).sum()))
    report['both_correct'] = int((pred == y).all(1).sum())
    return report


def add(total, row):
    for k,v in row.items():
        if isinstance(v,dict):
            add(total.setdefault(k,{}),v)
        else:
            total[k] = total.get(k,0) + v


def audit_model(checkpoint, seed):
    layout, wiring = raw_layout(seed), channels(seed)
    result = {}
    for name in ('full','bytes','unpaired'):
        model = checkpoint['models'][name]
        ids = set()
        for channel, _ in programs(model):
            if name == 'bytes':
                ids.update(layout[j] for j in checkpoint['fronts'][name]['tests'][channel])
            else:
                ids.add(channel)
        result[name] = dict(channels=sorted(ids), correct_sources=ids == {v[0] for v in wiring.values()},
                            groups=len(model['groups']), programs=len(programs(model)),
                            candidates=model['candidates'])
    return dict(selected=result, wiring=wiring)


def restart(file, events, raw, memory):
    with TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/'resume.npz', Path(tmp)/'pred.npz'
        np.savez(src,events=events[:,-1:],raw=raw[:,-1:],**memory)
        subprocess.run([sys.executable,str(Path(__file__).with_name('sense_replay.py')),
                        str(file),str(src),str(dst)],check=True)
        with np.load(dst,allow_pickle=False) as z:
            return {name:z[name] for name in z.files}


def forecasts(checkpoint, file, events, raw, rng, resume):
    # No simulator factors, labels or group IDs enter this function.
    models, fronts = checkpoint['models'], checkpoint['fronts']
    pred, memory = {}, {}
    for name, model in models.items():
        data = encode(fronts[name],raw) if name in fronts else events
        pred[name] = predict(model, data[:,-1:] if name == 'present' else data)
        if name in ('full','bytes'):
            memory[name] = remember(model,data[:,:-1])
    full = models['full']
    saved = memory['full']
    final = events[:,-1:]
    for name, mem in [('erased',np.zeros_like(saved)),('swapped',rng.permutation(saved))]:
        pred[name] = readout(full,remember(full,final,mem))
    if resume:
        restored = restart(file,events,raw,memory)
        for name, values in restored.items():
            assert np.array_equal(pred[name], values)
            pred[name+'_reloaded'] = values
    # A single fresh permutation kept fixed over all frames in this test batch.
    rewired = np.take(raw,rng.permutation(raw.shape[-1]),axis=-1)
    pred['rewired'] = predict(models['bytes'],encode(fronts['bytes'],rewired))
    # Flip event values only. Preserve silence, occurrence times and the final light.
    noise = rng.integers(100,size=events[:,:-1].shape)
    for percent in (1,5):
        modified = events.copy()
        mask = (noise < percent) & (modified[:,:-1] != 0)
        before = modified[:,:-1]
        before[mask] = 3 - before[mask]
        pred[f'flip_{percent}'] = predict(full,modified)
    return pred


def evaluate_seed(job):
    out, seed = job
    file = out/f'{seed}.json'
    checkpoint = load(file)
    report = {}
    for pos, tag in enumerate(TESTS):
        events, factors, groups = make(seed,tag)
        raw, hidden, order = make_raw(seed,tag)
        assert np.array_equal(factors,hidden) and np.array_equal(groups,order)
        predictions = forecasts(checkpoint,file,events,raw,np.random.default_rng([87812,seed,pos]),
                                resume=tag=='challenge')
        truth = targets(factors)
        scores = {name:metrics(truth, p) for name,p in predictions.items()}
        pairs = {name:summarize(factors,groups,predictions[name]) for name in ('full','bytes')}
        # Conflicting historical clues isolate the need for the current lane.
        differs = factors[:,1] != factors[:,2]
        conflict = {name:metrics(truth[differs],p[differs]) for name,p in predictions.items()}
        report[tag] = dict(scores=scores,pairs=pairs,conflict=conflict)
        if tag == 'challenge':
            # Save the actual outcomes separately from predictions for independent checks.
            np.savez_compressed(out/f'{seed}-predictions.npz',**predictions)
            np.savez_compressed(out/f'{seed}-key.npz',factors=factors, groups=groups)
    print('Scored world',seed,flush=True)
    return report, audit_model(checkpoint, seed)


def run(out, workers):
    total, audits, records = {}, {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for s,(report,audit) in zip(SEEDS,pool.map(evaluate_seed,[(out,s) for s in SEEDS])):
            add(total,report)
            audits[str(s)] = audit
            records[str(s)] = {k:{name:v['scores'][name] for name in ('full','bytes','flip_5')}
                               for k,v in report.items()}
    result = dict(splits=total,discovery=audits,per_seed=records)
    (out/'senses.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    for name,row in total['challenge']['scores'].items():
        print(name, 'right / wrong / withheld / right if forced zero',
              [[row[k][f] for f in ('correct','wrong','withheld','forced_zero_correct')]
               for k in LABELS])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/senses'))
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    run(args.out,args.workers)
