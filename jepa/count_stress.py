"""Exploratory check with uneven response frequencies and a continuous control."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .count_experiment import N_TRAIN, N_TEST, arguments, patterns, test_layouts
from .count_groups import discover
from .count_metrics import score
from .discovery import hidden
from .model import JEPA
from .world import train_batch, split_layouts

CASES = (3, 4, 8, None)
NOISE = (.1, .25, .5)


def samples(seed, display, count):
    rng = np.random.default_rng([seed, display, 7357])
    # Adjacent quadrants of a new four-point ring form an orthogonal frame.
    frame = patterns(seed+1000, display, 4)[:2]
    gaps = rng.uniform(.7, 1.3, 16)
    u = rng.random(N_TRAIN + N_TEST)
    if count is None:
        # No discrete groups. Allow every point on the same continuous circle.
        labels = None
        theta = 2*np.pi*u
    else:
        weights = np.linspace(1., 4., count)
        labels = np.searchsorted(np.cumsum(weights)/weights.sum(), u)
        step = gaps[:count]
        angles = 2*np.pi * np.r_[0, np.cumsum(step)[:-1]] / step.sum()
        theta = angles[labels]
    changes = np.column_stack((np.cos(theta), np.sin(theta))) @ frame
    noise = rng.standard_normal(changes.shape)
    a = train_batch(rng, split_layouts()['train'], N_TRAIN)[0][:, -1]
    b = train_batch(rng, test_layouts(), N_TEST)[0][:, -1]
    return np.vstack([a, b]), changes, noise, labels


def run(job):
    switches, seed, display = job
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    rows = []
    for count in CASES:
        rest, change, noise, labels = samples(seed, display, count)
        reference = hidden(teacher, rest)
        for sigma in NOISE:
            neural = hidden(teacher, rest+(change+sigma*noise).astype(np.float32)) - reference
            model = discover(neural[:N_TRAIN])
            eig = model.eigenvalues
            gap = float(np.max(eig[:-1] - eig[1:])) if len(eig)>1 else None
            row = dict(seed=seed, display=display, outcomes=count, noise=sigma,
                       predicted=model.count, gap=gap, rank=model.basis.shape[1])
            if count is not None:
                a, b = model.predict(neural[:N_TRAIN]), model.predict(neural[N_TRAIN:])
                row.update(score(labels[:N_TRAIN], labels[N_TRAIN:], a, b))
            rows.append(row)
    return rows


def main():
    args = arguments()
    jobs = [(args.switches, s, d) for s in args.seeds for d in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for group in pool.map(run, jobs) for r in group]
    summary = []
    for count in CASES:
        for sigma in NOISE:
            trials = [r for r in rows if r['noise'] == sigma and r['outcomes'] == count]
            gaps = [r['gap'] for r in trials if r['gap'] is not None]
            line = dict(outcomes=count, noise=sigma, trials=len(trials),
                        guesses=dict(sorted(Counter(r['predicted'] for r in trials).items())),
                        mean_gap=float(np.mean(gaps)) if gaps else None)
            if count is not None:
                line.update(hits=sum(r['predicted']==count for r in trials),
                            ari=float(np.mean([r['ari'] for r in trials])),
                            accuracy=float(np.mean([r['accuracy'] for r in trials])))
            summary.append(line)
            print(line)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/'stress.json').write_text(json.dumps(dict(seeds=args.seeds, summary=summary,
                                                       runs=rows), indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
