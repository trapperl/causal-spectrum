"""Blind evaluations of frozen rules against no warning and the old 12-run rule."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from revisit_bench import BANDS
from revisit_policy import DELAY, WARM
from warning_discover import HISTORY, HORIZON
from warning_policy import run
from warning_world import make, TEST, TRAIN

SEED, WORLDS, STEPS = 630109, 1024, 1024
OLD = ([dict(keys=[0, 1], table=9, length=12, misses=0)], 16)
NAMES = ('no_warning', 'old_rule', 'learned')


def compare(diff):
    """One paired observation per independent stream, including for pooled tasks."""
    return dict(delta_points=round(float(100*diff.mean()), 5),
                se_points=round(float(100*diff.std(ddof=1)/len(diff)**.5), 5),
                wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                losses=int((diff < 0).sum()))


def forecast(ids, bits, truth, alarms):
    """Warnings on an unaltered trajectory, without pausing any source.

    Score against clean future errors while requiring the same source to
    supply both the historical window and the next four readings.
    """
    changes = np.zeros_like(ids, dtype=np.int32)
    changes[:, 1:] = ids[:, 1:] != ids[:, :-1]
    changes = changes.cumsum(1)
    err = (bits != truth).cumsum(1)
    t = np.arange(WARM+HISTORY-1, bits.shape[1]-HORIZON-DELAY)
    good = changes[:, t+HORIZON] == changes[:, t-HISTORY+1]
    failures = (err[:, t+HORIZON]-err[:, t]) >= 2
    flags = alarms[:, t] & good
    return dict(eligible=int(good.sum()), future_failures=int((failures & good).sum()),
                warned=int(flags.sum()), warned_failures=int((flags & failures).sum()))


def test_world(w, plan):
    def ask(t, ix, selected):
        return w['reports'][ix, t, selected]
    # The extra copy of the learned detector leaves routing unchanged.
    ids, bits, alerts = run(w['primary'], w['feedback'], ask,
                            [([], 0), OLD, plan, (plan[0], 0)])
    if not np.array_equal(ids[0], ids[3]):
        raise AssertionError('An inactive warning changed the trajectory')
    report = dict(forecast=forecast(ids[0], bits[0], w['truth'], alerts[3]), bands={})
    switches = w['switch']
    ix = np.arange(len(switches))[:, None]
    pos = switches[:, None] + np.arange(-64, 256)
    correct = (bits[:3] == w['truth'])[:, ix, pos]
    warnings = alerts[:3, ix, pos]
    for start, end in BANDS + [(0, 256)]:
        s = slice(start+64, end+64)
        local = correct[:, :, s]
        effects = local.mean(axis=2)
        report['bands'][f'{start}:{end}'] = dict(
            n=int(local[0].size),
            correct={name:int(local[i].sum()) for i,name in enumerate(NAMES)},
            pauses={name:int(warnings[i,:,s].sum()) for i,name in enumerate(NAMES)},
            comparisons={NAMES[i]:compare(effects[2] - effects[i]) for i in (0, 1)})
    return report, ids[:3, ix, pos[:, 64:64+DELAY]], correct


def evaluate(model, n=WORLDS):
    chosen = model['refined']['chosen']
    plan = chosen['rules'], chosen['hold']
    results, early, pooled = {}, {}, []
    for name in TEST:
        world = make(SEED, n, STEPS, name)
        results[name], early[name], correct = test_world(world, plan)
        if name in TRAIN[1:]:
            pooled.append(correct)
        print('scored', name, flush=True)
    for name in TEST:
        if name in ('stable', 'all_shared'):
            continue
        first = early[name]
        if (not np.array_equal(first[:, :, 0], early['stable'][:, :, 0])
                or not np.array_equal(first[0], early['stable'][0])):
            raise AssertionError('Future information reached a decision')
        different = (first != early['stable']).any(axis=2)
        results[name]['early_rerouted_streams'] = dict(zip(NAMES, different.sum(1).tolist()))
    if not np.array_equal(early['swap'], early['shared_feedback']):
        raise AssertionError('An unreleased check changed a choice')
    combined = {}
    for k in (16, 256):
        counts = np.stack(pooled)[:, :, :, 64:64+k].sum(axis=(0, 3))
        effects = counts/(len(pooled)*k)
        combined[str(k)] = dict(n=n*len(pooled)*k,
            correct=dict(zip(NAMES, counts.sum(1).tolist())),
            comparisons={NAMES[i]:compare(effects[2]-effects[i]) for i in (0,1)})
    return dict(seed=SEED, streams=n, steps=STEPS, aggregate_conditions=list(TRAIN[1:]),
                aggregate=combined, results=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    raw = (args.out/'model.json').read_bytes()
    result = evaluate(json.loads(raw))
    result['model_sha256'] = sha256(raw).hexdigest()
    (args.out/'evaluation.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
