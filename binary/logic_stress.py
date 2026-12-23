"""Exploratory confirmation on 20 fresh worlds with random disjoint state splits."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path

import numpy as np

from logic_bench import score
from logic_rules import fit, predict
from logic_world import WIDTH, DISTRACTORS, ACTIONS, step

NEW = tuple(range(901, 921))


def evaluate(seed):
    rng = np.random.default_rng([87570, seed])
    ids = rng.permutation(1 << WIDTH)
    states = ((ids[:, None] >> np.arange(WIDTH)) & 1).astype(np.uint8)
    current, test = np.split(states, 2)
    totals = defaultdict(Counter)
    for action in range(ACTIONS):
        nuisance = rng.integers(2, size=(len(states), DISTRACTORS), dtype=np.uint8)
        x, q = np.split(np.column_stack([states, nuisance]), 2)
        y = step(seed, current, action)
        models = {f'clean_{n}': fit(x[:n], y[:n]) for n in (16, 32, 64, 128)}
        corrupt = rng.integers(100, size=y.shape)
        for percent in (5, 10, 20):
            noisy = y ^ (corrupt < percent)
            models[f'train_output_{percent}'] = fit(x, noisy, mode='robust')
        noisy_x = x.copy()
        noisy_x[:, :WIDTH] ^= rng.integers(20, size=current.shape) == 0
        models['train_input_5'] = fit(noisy_x, y, mode='robust')
        noisy_q = q.copy()
        noisy_q[:, :WIDTH] ^= rng.integers(20, size=test.shape) == 0
        predictions = {k: predict(m, q) for k, m in models.items()}
        predictions['test_input_5'] = predict(models['clean_128'], noisy_q)
        truth = step(seed, test, action)
        for name, pred in predictions.items():
            totals[name].update(score(test, pred, truth))
    return totals


def run():
    rows = {str(seed): evaluate(seed) for seed in NEW}
    totals = defaultdict(Counter)
    for row in rows.values():
        for key, values in row.items():
            totals[key].update(values)
    return dict(overall=totals, by_seed=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/logic'))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    result = run()
    (args.out/'stress.json').write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
    for k, v in result['overall'].items():
        print(k, v['exact'], v['wrong'], v['withheld'], 'of', v['states'])
