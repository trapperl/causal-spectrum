"""Keep the pause fixed while replacing individual learned warnings."""
import argparse
import json
from pathlib import Path

import numpy as np

from warning_bench import OLD, SEED, STEPS, WORLDS, compare
from warning_policy import run
from warning_world import TEST, TRAIN, make


def arms(chosen):
    rules, hold = chosen['rules'], chosen['hold']
    groups = dict(learned=(rules, hold), original=OLD, old_same_hold=(OLD[0], hold),
                  new_old_hold=(rules, OLD[1]))
    for i in range(len(rules)):
        groups['omit_'+str(i)] = (rules[:i] + rules[i+1:], hold)
    return groups


def summary(counts, n):
    return dict(n=n*len(counts['learned']),
        correct={k:int(c.sum()) for k,c in counts.items()},
        paired={k:compare((counts['learned']-c)/n)
                for k,c in counts.items() if k != 'learned'})


def controls(out):
    model = json.loads((out/'model.json').read_text())
    evaluation = json.loads((out/'evaluation.json').read_text())
    methods = arms(model['refined']['chosen'])
    results, combined = {}, {}
    for name in TEST:
        w = make(SEED, WORLDS, STEPS, name)
        def ask(t, ix, devices):
            return w['reports'][ix, t, devices]
        _, bits, _ = run(w['primary'], w['feedback'], ask, list(methods.values()))
        rows = np.arange(WORLDS)[:, None]
        times = w['switch'][:, None] + np.arange(256)
        correct = bits[:, rows, times] == w['truth'][rows, times]
        counts = dict(zip(methods, correct.sum(2)))
        results[name] = summary(counts, 256)
        expected = evaluation['results'][name]['bands']['0:256']['correct']
        for method, earlier in [('learned','learned'), ('original','old_rule')]:
            if results[name]['correct'][method] != expected[earlier]:
                raise AssertionError('Replay differs from the original comparison')
        if name in TRAIN[1:]:
            for k, c in counts.items():
                combined[k] = combined.get(k, 0) + c
    data = dict(results=results, aggregate=summary(combined, 256*(len(TRAIN)-1)))
    (out/'controls.json').write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')
    print(data['aggregate'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    controls(p.parse_args().out)
