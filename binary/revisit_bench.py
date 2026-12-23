"""Matched CPU experiment on source selection after an unannounced change."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from revisit_policy import DELAY, RECENT, WARM, WINDOWS, WEIGHTS, run
from revisit_world import CONDITIONS, make

DEV, TEST = 620101, 620102
STEPS, TRAIN_WORLDS, TEST_WORLDS = 1024, 128, 1024
BANDS = [(-64, 0), (0, 16), (16, 32), (32, 64), (64, 128), (128, 256)]


def replay(w, plans):
    def ask(t, worlds, source):
        return w['reports'][worlds, t, source]
    ids, outputs = run(w['primary'], w['feedback'], ask, plans)
    return ids, outputs


def tune():
    """Rank configurations solely by prediction of eventually released checks."""
    plans = list(product(WINDOWS, WEIGHTS))
    scores = np.zeros(len(plans), np.int64)
    for offset, condition in enumerate(('stable', 'swap')):
        d = make(DEV, TRAIN_WORLDS, STEPS, condition)
        _, y = replay(d, plans)
        interval = slice(WARM, STEPS-DELAY)
        scores += (y[:, :, interval] == d['feedback'][None, :, interval]).sum(axis=(1, 2))
    restricted = np.asarray([p[1] == 0 for p in plans])
    best = plans[scores.argmax()]
    plain = plans[np.where(restricted, scores, -1).argmax()]
    methods = dict(cycle='cycle', frozen='frozen', lifetime=(0, 0), feedback=plain,
                   same_window=(best[0], 0), combined=best)
    return methods, [dict(window=a, weight=b, hits=int(c)) for (a,b),c in zip(plans, scores)]


def paired(a, b):
    """Difference in correct answers. Each stream is a paired sampling unit."""
    gains = a.astype(np.int64) - b.astype(np.int64)
    effect = gains.mean(axis=1)
    return dict(delta_points=round(100*effect.mean(), 5),
                se_points=round(100*effect.std(ddof=1)/len(effect)**.5, 5),
                wins=int((effect > 0).sum()), ties=int((effect == 0).sum()),
                losses=int((effect < 0).sum()))


def evaluate(w, ids, reports, methods):
    names = list(methods)
    times = w['switch'][:, None] + np.arange(-64, 256)
    rows = np.arange(len(times))[:, None]
    truth = w['truth'][rows, times]
    best = w['best'][rows, times]
    results, correct = {}, {}
    for name, chosen, guess in zip(names, ids, reports, strict=True):
        pred = guess[rows, times]
        pick = chosen[rows, times]
        ok = correct[name] = pred == truth
        follow = pick == best
        bands = {}
        for lo, hi in BANDS:
            s = slice(64+lo, 64+hi)
            bands[f'{lo}:{hi}'] = dict(n=int(ok[:,s].size), hits=int(ok[:,s].sum()),
                                       chose_best=int(follow[:,s].sum()))
        entire = slice(WARM, None)
        results[name] = dict(bands=bands, n=int(guess[:,entire].size),
                             hits=int((guess[:,entire] == w['truth'][:,entire]).sum()),
                             check_hits=int((guess[:,entire] == w['feedback'][:,entire]).sum()),
                             post_hits=int(ok[:,64:].sum()), post_n=int(ok[:,64:].size),
                             post_best=int(follow[:,64:].sum()))
    comparisons = {}
    for name in ('same_window', 'feedback', 'frozen', 'lifetime'):
        comparisons[name] = {k: paired(correct['combined'][:,s], correct[name][:,s])
                             for k,s in [('early', slice(64, 80)), ('post', slice(64, None))]}
    return dict(methods=results, paired=comparisons)


def contrasts(stable, shifted, switch, methods):
    """Did choices change before feedback could show that sources swapped?"""
    rows = np.arange(len(switch))[:, None]
    times = switch[:, None] + np.arange(DELAY)
    results = {}
    for name, before, after in zip(methods, stable, shifted, strict=True):
        if not np.array_equal(before[rows, times[:, :1]], after[rows, times[:, :1]]):
            raise AssertionError('The switch leaked into the first choice')
        diff = before[rows, times] != after[rows, times]
        if methods[name] in ('cycle','frozen') or not methods[name][1]:
            if diff.any():
                raise AssertionError('Feedback-only model saw a post-switch result too early')
        results[name] = dict(changed=int(diff.sum()), streams=int(diff.any(axis=1).sum()),
                             n=int(diff.size))
    return results


def experiment():
    methods, grid = tune()
    results, choices = {}, {}
    for condition in CONDITIONS:
        w = make(TEST, TEST_WORLDS, STEPS, condition)
        ids, y = replay(w, list(methods.values()))
        results[condition] = evaluate(w, ids, y, methods)
        if condition != 'all_shared':
            choices[condition] = ids
        print('completed', condition, flush=True)
    switch = w['switch']
    diff = {k: contrasts(choices['stable'], choices[k], switch, methods)
            for k in ('swap', 'silent')}
    if any(not np.array_equal(a[:k+DELAY], b[:k+DELAY])
           for left, right in zip(choices['swap'],choices['shared_feedback'])
           for a,b,k in zip(left,right,switch)):
        raise AssertionError('A future feedback bit influenced an earlier choice')
    return dict(settings=dict(dev=DEV, test=TEST, steps=STEPS, warmup=WARM,
                development_streams_per_condition=TRAIN_WORLDS, test_streams=TEST_WORLDS,
                delay=DELAY, immediate_window=RECENT), methods=methods, grid=grid,
                results=results, early_choice_changes=diff)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = experiment()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/'revisit.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(result['methods'])
