"""Replay saved models, check the 96-frame forecasts and compare published counts."""
import argparse
from pathlib import Path

import numpy as np

from logic_rules import load
from sense_bench import add, metrics
from sense_bytes import describe, encode
from sense_exclusive import FRESH, joined, propose
from sense_memory import predict
from sense_pairs import summarize
from sense_transfer import changed
from sense_world import SEEDS, make, make_raw, targets


def replay_resolved(model, x):
    """Separate interpreter for checkpoints that commit on every row.

    Evaluate every tied table, starting with empty memory. Verify that all
    members agree on each summary before ordinary truth-table indexing.
    """
    features = []
    for group in model['groups']:
        values = []
        for j, code, flip in group:
            table = np.array([[0, code & 1, (code >> 1) & 1],
                              [1, (code >> 2) & 1, code >> 3]], dtype=np.uint8)
            state = np.zeros(len(x), dtype=np.uint8)
            for event in x[:,:,j].T:
                state = table[state,event]
            values.append(state ^ flip)
            np.testing.assert_array_equal(values[0], values[-1])
        features.append(values[0])
    result = []
    for rules in model['rules']:
        candidates = []
        for keys, table in rules:
            index = sum(features[k] * (1 << bit) for bit,k in enumerate(reversed(keys)))
            candidates.append(np.array(table, dtype=np.int8)[index])
            np.testing.assert_array_equal(candidates[0], candidates[-1])
        result.append(candidates[0])
    return np.column_stack(result)


def verify(out):
    if not __debug__:
        raise ValueError('Run without -O so checks are enabled')
    for ref in Path(__file__).with_name('sense-results').glob('*.json'):
        assert load(ref) == load(out/ref.name), ref.name
    summary = load(out/'senses.json')
    roles = load(out/'roles.json')
    grouped = load(out/'exclusive.json')
    scored, reverse = {}, {}
    for seed in SEEDS:
        model = load(out/f'{seed}.json')
        new = load(out/f'reversed-{seed}.json')
        x, f, ids = make(seed,'challenge')
        raw, _, _ = make_raw(seed,'challenge')
        z = encode(model['fronts']['bytes'],raw)
        with np.load(out/f'{seed}-key.npz',allow_pickle=False) as key:
            np.testing.assert_array_equal(f,key['factors'])
            np.testing.assert_array_equal(ids,key['groups'])
        y = targets(f)
        conflict = f[:,1] != f[:,2]
        with np.load(out/f'{seed}-predictions.npz',allow_pickle=False) as saved:
            for name, data in [('full',x),('bytes',z)]:
                output = replay_resolved(model['models'][name],data)
                np.testing.assert_array_equal(output,saved[name])
                np.testing.assert_array_equal(output,saved[name+'_reloaded'])
                alt = changed(seed,x)
                add(reverse,{'frozen_'+name:metrics(alt,output),
                             'refit_'+name:metrics(alt,predict(new[name],data))})
            add(scored,dict(
                scores={k:metrics(y,p) for k,p in saved.items()},
                conflict={k:metrics(y[conflict],p[conflict]) for k,p in saved.items()},
                pairs={k:summarize(f,ids,saved[k]) for k in ('full','bytes')}))
    assert scored == summary['splits']['challenge']
    assert reverse == roles['scores']
    print('Verified main checkpoints, restarts, all 96-frame scores, pairs and reversals.')
    for label, seeds in [('development',SEEDS),('fresh',FRESH)]:
        total = {}
        for seed in seeds:
            checkpoint = load(out/f'exclusive-{seed}.json')
            front, pairs = checkpoint['front'], checkpoint['pairs']
            training, _, _ = make_raw(seed,'train')
            assert front == describe(training) and pairs == propose(training,front)
            x, f, _ = make(seed,'challenge')
            raw, _, _ = make_raw(seed,'challenge')
            base, extra = encode(front,raw), joined(raw,front,pairs)
            scores = {}
            for name, model in checkpoint['models'].items():
                data = base if name.startswith('original_') else extra
                truth = targets(f) if name == 'enhanced_standard' else changed(seed,x)
                p = predict(model,data)
                if name.startswith('enhanced_'):
                    np.testing.assert_array_equal(p,replay_resolved(model,data))
                scores[name] = metrics(truth,p)
            assert scores == grouped[label]['worlds'][str(seed)]['scores']
            add(total,scores)
        assert total == grouped[label]['totals']
        print('Verified grouping and predictions in',len(seeds),label,'worlds.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('runs/senses'))
    verify(parser.parse_args().out)
