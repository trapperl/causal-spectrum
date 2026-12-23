"""Separate discovery data from policy selection and clean evaluation."""
import json
from pathlib import Path
import argparse
import numpy as np

from revisit_policy import run as baseline, DELAY, WARM
from warning_discover import discover
from warning_world import TRAIN, make

FIT, DEV, INDIVIDUAL, JOINT = 630101, 630102, 630103, 630104
FIT_WORLDS, DEV_WORLDS = 96, 128
HOLDS = (4, 16, 48)
REPLICATIONS = 5
STEPS = 1024


def fit_data():
    rows = []
    for i, kind in enumerate(TRAIN):
        w = make(FIT + 100*i, FIT_WORLDS, STEPS, kind)
        def ask(t, ids, sources):
            return w['reports'][ids, t, sources]
        source, guesses = baseline(w['primary'], w['feedback'], ask, [(144, 0)])
        rows.append((w['primary'], source[0], guesses[0], w['feedback']))
    return tuple(np.concatenate(group) for group in zip(*rows))


def score_plans(plans, seed, worlds=DEV_WORLDS):
    from warning_policy import run
    scores = np.zeros(len(plans), dtype=np.int64)
    for i, kind in enumerate(TRAIN):
        w = make(seed + 100*i, worlds, STEPS, kind)
        def ask(t, ids, sources):
            return w['reports'][ids, t, sources]
        _, bits, _ = run(w['primary'], w['feedback'], ask, plans)
        s = slice(WARM, STEPS-DELAY)
        scores += (bits[:, :, s] == w['feedback'][None, :, s]).sum(axis=(1, 2))
    return scores


def tune(rules):
    plans = [([], 0)] + [(rules[:j], h) for j in range(1, len(rules)+1) for h in HOLDS]
    scores = score_plans(plans, DEV)
    grid = [dict(count=len(p), hold=h, correct=int(v)) for (p, h), v in zip(plans, scores)]
    return grid[scores.argmax()], grid


def refine(rules):
    """Score each proposal alone, with the option of requiring all matches.

    On a second disjoint set, test cumulative combinations ranked by the
    first set's gain. Include doing nothing at both selection steps.
    """
    options, grid = [([], 0)], [dict(rule=None, hold=0)]
    for j, rule in enumerate(rules):
        for misses in range(rule['misses']+1):
            for h in HOLDS:
                candidate = dict(keys=rule['keys'], table=rule['table'],
                                 length=rule['length'], misses=misses)
                options.append(([candidate], h))
                grid.append(dict(rule=j, misses=misses, hold=h))
    scores = score_plans(options, INDIVIDUAL)
    for item, score in zip(grid, scores):
        item['correct'] = int(score)
    sets, indices = [([], 0)], [[]]
    for h in HOLDS:
        ranked = [i for i in range(1, len(grid))
                  if grid[i]['hold'] == h and scores[i] > scores[0]]
        seen, selected = set(), []
        for i in sorted(ranked, key=lambda j: -int(scores[j])):
            if grid[i]['rule'] in seen:
                continue
            seen.add(grid[i]['rule'])
            selected.append(i)
            indices.append(selected.copy())
            sets.append(([options[k][0][0] for k in selected], h))
    # The first two leading development scores were close. Freeze the
    # candidate sets and pool five disjoint development batches before testing.
    replications = np.stack([score_plans(sets, JOINT+j) for j in range(REPLICATIONS)])
    joint = replications.sum(0)
    selection = [dict(indices=k, correct=int(joint[j]), batches=replications[:,j].tolist())
                 for j,k in enumerate(indices)]
    best = joint.argmax()
    rules, hold = sets[best]
    return dict(individual_seed=INDIVIDUAL, joint_seed=JOINT, grid=grid, joint=selection,
                chosen=dict(rules=rules, hold=hold, correct=int(joint[best])))


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    result = discover(*fit_data())
    print('Discovered', result, flush=True)
    winner, grid = tune(result['rules'])
    result.update(chosen=winner, validation=grid, fit_seed=FIT, validation_seed=DEV,
                  fit_worlds=FIT_WORLDS, validation_worlds=DEV_WORLDS)
    result['refined'] = refine(result['rules'])
    (out/'model.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    print('Selected', winner, 'then', result['refined']['chosen'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    train(p.parse_args().out)
