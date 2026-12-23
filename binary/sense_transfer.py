"""Exploratory role reversal. Keep all observations fixed, change only outcomes."""
import argparse
from pathlib import Path

import numpy as np

from logic_rules import load,save
from sense_bench import add, metrics
from sense_bytes import encode
from sense_memory import train, predict, programs
from sense_world import SEEDS, channels, make, make_raw, targets


def changed(seed, events):
    # This evaluator defines a new world, never accessed by the learned rules.
    layout = channels(seed)
    sounds = events[:,:,layout['audio'][0]]
    taps = events[:,:,layout['touch'][0]]
    lane = events[:,-1,layout['vision'][0]] - 1
    odd_high_tones = (sounds==2).sum(axis=1)%2
    assert (taps!=0).any(1).all()
    final_tap = taps[np.arange(len(taps)), -1-(taps[:,::-1]!=0).argmax(1)] - 1
    return targets(np.column_stack([lane, odd_high_tones, final_tap]))


def run(out):
    results, details = {}, {}
    for seed in SEEDS:
        old = load(out/f'{seed}.json')
        front = old['fronts']['bytes']
        x, _, _ = make(seed,'train')
        raw, _, _ = make_raw(seed,'train')
        outcome = changed(seed,x)
        new = dict(full=train(x,outcome), bytes=train(encode(front,raw),outcome))
        path = out/f'reversed-{seed}.json'
        save(path,new)
        new = load(path)
        q, _, _ = make(seed,'challenge')
        rawq, _, _ = make_raw(seed,'challenge')
        predictions = {}
        for key, obs in [('full',q),('bytes',encode(front,rawq))]:
            predictions['frozen_'+key] = predict(old['models'][key], obs)
            predictions['refit_'+key] = predict(new[key],obs)
        truth = changed(seed,q)
        add(results, {k:metrics(truth, pred) for k,pred in predictions.items()})
        detail = {}
        for sense, ids in channels(seed).items():
            detail[sense] = {k:sorted(set(code for j,code in programs(m) if j == ids[0]))
                             for k,m in [('before',old['models']['full']),('after',new['full'])]}
        details[str(seed)] = detail
        print('Reversed roles', seed, detail, flush=True)
    save(out/'roles.json',dict(scores=results,updates=details))
    print(results)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('runs/senses'))
    run(p.parse_args().out)
