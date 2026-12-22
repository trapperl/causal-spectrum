"""Exploratory sensor-noise stress test for grouping, independent of predictor training."""
import json

import numpy as np

from .discovery import calibration, differences, fit_latent, graph_partition
from .discovery_audit import agreement, orient
from .discovery_evaluate import layouts
from .discovery_train import arguments
from .world import observed_effects, train_batch


def measure(seed, sigma):
    # Held-out placements from the discovery study, independent texture and timing.
    rng = np.random.default_rng(95300 + seed)
    x, y = calibration(seed)
    a, b = train_batch(rng, layouts()[1], 2048)
    cal_truth, test_truth = observed_effects(x, y), observed_effects(a, b)
    training = differences(x, y) + sigma * rng.standard_normal(y.shape)
    test = differences(a, b) + sigma * rng.standard_normal(b.shape)
    groups = [len(graph_partition(d)[0]) for d in training.swapaxes(0, 1)]
    # Same two-group axis estimator as in the layer tests, here on image changes.
    axis = fit_latent(training)
    displays = np.arange(4)
    orientation = orient(axis.assign(training, displays), cal_truth)
    learned = axis.assign(test, displays) * orientation
    manual = np.sign(test.sum(axis=-1))
    return dict(seed=seed, sigma=sigma, graph_counts=groups,
                axis_pct=float(agreement(learned, test_truth).mean()),
                brightness_pct=float(agreement(manual, test_truth).mean()))


def main():
    args = arguments()
    results = {}
    for sigma in (0., 0.01, 0.1, 0.25):
        runs = [measure(seed, sigma) for seed in args.seeds]
        avg = {k: float(np.mean([r[k] for r in runs])) for k in ('axis_pct', 'brightness_pct')}
        avg['two_groups'] = sum(n == 2 for r in runs for n in r['graph_counts'])
        results[str(sigma)] = dict(means=avg, runs=runs)
        print(sigma, avg, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/'noise.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
