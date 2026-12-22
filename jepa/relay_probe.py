"""Exploratory frozen-feature diagnostic. Separate from action prediction."""
import argparse
import json
from pathlib import Path

import numpy as np

from .evaluate import percent, ridge
from .model import ARMS
from .relay import ARCHITECTURES, PAIRS, Relay
from .train import SEEDS
from .world import STATES, panel, split_layouts

N_PCS = 16


def probe_inputs():
    # New layouts and rendering seeds, disjoint from both earlier experiments.
    codes = np.random.default_rng(104729).permutation(16**4)[384:512]
    unseen = (codes[:, None] // (16 ** np.arange(4))) % 16
    used = np.concatenate(list(split_layouts().values()))
    assert len(np.unique(np.concatenate([used, unseen]), axis=0)) == 512
    return (panel(split_layouts()['train'], 7006)[0], panel(unseen, 7007)[0])


def labels(hist):
    # These are diagnostic labels. They never enter the frozen encoder or
    # any probe at inference. All six comparisons occur in the training set.
    signs = np.tile(STATES, (len(hist)//16, 1))
    return signs, signs[:, PAIRS[:, 0]] * signs[:, PAIRS[:, 1]]


def classify(x, y, a, b):
    w, bias = ridge(x, y)
    return percent((a @ w + bias) * b)


def quadratic(x):
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((x, x[:, i] * x[:, j]))


def diagnose(model, inputs):
    train, test = inputs
    s0, y0 = labels(train)
    s1, y1 = labels(test)
    z0 = model.encode(train)[0].astype(np.float64)
    z1 = model.encode(test)[0].astype(np.float64)
    center = z0.mean(0)
    _, basis = np.linalg.eigh((z0-center).T @ (z0-center))
    x = (z0 - center) @ basis[:, -N_PCS:]
    a = (z1 - center) @ basis[:, -N_PCS:]
    scale = np.maximum(x.std(axis=0), 1e-6)
    x, a = x / scale, a / scale
    w, b = ridge(z0, s0)
    singles = z1 @ w + b
    combined = singles[:, PAIRS[:, 0]] * singles[:, PAIRS[:, 1]]
    return dict(single_linear_pct=percent(singles * s1),
                single_then_compare_pct=percent(combined * y1),
                pair_linear_pct=classify(x, y0, a, y1),
                pair_quadratic_pct=classify(quadratic(x), y0, quadratic(a), y1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/relay'))
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    inputs = probe_inputs()
    runs, summary = [], {}
    sources = dict(switches=args.switches, **{k: args.out/k for k in ARCHITECTURES})
    for seed in args.seeds:
        rows = {'untrained': diagnose(Relay(seed), inputs)}
        for src, root in sources.items():
            for arm in ARMS:
                path = root / f'{seed}-{arm}' / 'step-320.npz'
                rows[src+'_'+arm] = diagnose(Relay.load(path), inputs)
        runs.append(dict(seed=seed, scores=rows))
        print('Frozen features evaluated', seed, flush=True)
    for name, scores in runs[0]['scores'].items():
        summary[name] = {key: float(np.mean([r['scores'][name][key] for r in runs]))
                         for key in scores}
    result = dict(pcs=N_PCS, train_seed=7006, test_seed=7007, test_layouts=128,
                  mean=summary, runs=runs)
    (args.out/'probes.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
