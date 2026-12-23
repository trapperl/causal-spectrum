"""Follow-up after a fixed weight on recent primary agreement failed to help."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from revisit_bench import STEPS, TEST_WORLDS, paired, BANDS
from revisit_policy import DELAY, WARM, RECENT, run
from revisit_world import make, CONDITIONS

# Freeze the best feedback-only policy from the first experiment.
BASE = (144, 0)
OFF = (RECENT+1, 0)
DEV, TEST = 620201, 620202
DEV_WORLDS = 256


def replay(w, alerts):
    def ask(t, worlds, source):
        return w['reports'][worlds, t, source]
    return run(w['primary'], w['feedback'], ask, [BASE]*len(alerts), alerts=alerts)


def tune():
    candidates = [OFF, *product((9, 10, 11, 12), (4, 16, 48))]
    hits = np.zeros(len(candidates), dtype=np.int64)
    for condition in ('stable', 'swap'):
        w = make(DEV, DEV_WORLDS, STEPS, condition)
        _, answers = replay(w, candidates)
        s = slice(WARM, STEPS-DELAY)
        hits += (answers[:, :, s] == w['feedback'][None, :, s]).sum(axis=(1,2))
    return candidates[hits.argmax()], [dict(threshold=t, hold=h, hits=int(v))
                                      for (t,h),v in zip(candidates, hits)]


def experiment():
    alert, scores = tune()
    results = {}
    choices = {}
    for name in CONDITIONS:
        w = make(TEST, TEST_WORLDS, STEPS, name)
        ids, y = replay(w, [OFF, alert])
        switch = w['switch']
        times = switch[:, None] + np.arange(-64, 256)
        index = np.arange(len(switch))[:, None]
        correct = (y == w['truth'][None, :, :])[:, index, times]
        chosen = ids[:, index, times]
        choices[name] = chosen
        group = {}
        for start, end in BANDS + [(0, 256)]:
            s = slice(start+64, end+64)
            base, learned = correct[:, :, s]
            group[f'{start}:{end}'] = dict(n=int(base.size), base=int(base.sum()),
                learned=int(learned.sum()), change=paired(learned, base))
        results[name] = group
    initial = slice(64, 64+DELAY)
    # Until feedback arrives, only changes in the selected source can
    # distinguish the swap and stable runs. A silent swap can change the
    # sample path despite leaving marginal agreement rates unchanged.
    for name in ('swap', 'silent'):
        before = choices['stable'][:, :, initial]
        after = choices[name][:, :, initial]
        if not np.array_equal(before[0], after[0]) or not np.array_equal(before[:,:,0], after[:,:,0]):
            raise AssertionError('A post-change observation leaked')
        results[name]['initial_divergences'] = int((before[1] != after[1]).any(axis=1).sum())
    if not np.array_equal(choices['shared_feedback'][:, :, initial], choices['swap'][:, :, initial]):
        raise AssertionError('An unreleased check changed a decision')
    return dict(dev=DEV, test=TEST, dev_streams=DEV_WORLDS, test_streams=TEST_WORLDS,
                fixed=BASE, alert=alert, grid=scores, results=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = experiment()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/'alert.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(result['alert'])
