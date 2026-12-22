"""Post-fit audit. Brightness labels here never enter a discovered model."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .discovery import calibration, differences, fit_graph, infer
from .discovery_evaluate import TEST_SEED, layouts
from .discovery_train import arguments, load_groups
from .model import JEPA
from .world import STATES, observed_effects, panel


def orient(codes, reference):
    """Fix at most one label swap per display, using calibration data only."""
    return np.where((codes * reference).sum(axis=0) >= 0, 1., -1.)


def agreement(pred, truth):
    return 100. * (pred == truth).mean(axis=0)


def leave_one_position_out(deltas, effects):
    """Exclude both signs of each local support, then test only that support."""
    rows = []
    for k, column in enumerate(deltas.swapaxes(0, 1)):
        _, ids = np.unique(column != 0, axis=0, return_inverse=True)
        for pos in np.unique(ids):
            held = ids == pos
            groups = fit_graph(column[~held, None, :])
            codes = groups.assign(column[:, None, :], np.array([0]))
            truth = effects[:, k:k+1]
            swap = orient(codes[~held], truth[~held])
            acc = agreement(codes[held] * swap, truth[held])
            rows.append(dict(display=k, position=int(pos), count=int(held.sum()),
                             accuracy=float(acc[0])))
    return rows


def audit(job):
    seed, switches, out = job
    folder = out / str(seed)
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    groups = load_groups(folder)
    for k, ref in infer(seed, teacher).items():
        # Eigenvector signs and component names may change across BLAS builds.
        sign = np.where((groups[k].weights * ref.weights).sum(1) < 0, -1., 1.)
        np.testing.assert_allclose(groups[k].weights, ref.weights*sign[:, None], atol=1e-6)
        np.testing.assert_allclose(groups[k].bias, ref.bias*sign, atol=1e-6)
    x, y = calibration(seed)
    test, candidates = panel(layouts()[1], TEST_SEED)
    # Score the actual four outcomes on each of the 2,048 held-out histories.
    # For a given scene the sign tuple order matches world.panel.
    labels = np.tile(STATES, (len(candidates), 1))
    base = np.arange(len(candidates)).repeat(len(STATES))
    displays = np.arange(y.shape[1])
    future = candidates[base[:, None], (labels > 0).astype(int), displays]
    seen = observed_effects(x, y)
    truth = observed_effects(test, future)
    np.testing.assert_array_equal(labels, truth)
    scores = {}
    for method, estimator in groups.items():
        cal = estimator.assign(differences(x, y, teacher, method), displays)
        test_codes = estimator.assign(differences(test, future, teacher, method), displays)
        swap = orient(cal, seen)
        scores[method] = dict(calibration=agreement(cal*swap, seen).tolist(),
                              held_out=agreement(test_codes*swap, truth).tolist())
    # A fixed orthogonal change of coordinates. Every 2 x 2 response
    # cancels in the sum, while all inner products are preserved.
    flip = np.ones(x.shape[-1], dtype=np.float32)
    flip[1::2] = -1.
    altered = fit_graph(differences(x, y) * flip)
    swap = orient(altered.assign(differences(x, y) * flip, displays), seen)
    changed = altered.assign(differences(test, future) * flip, displays)
    scores['zero_sum'] = dict(held_out=agreement(changed*swap, truth).tolist(),
                              brightness_tie_pct=float(100*(observed_effects(
                                  test*flip, future*flip) == 0).mean()))
    positions = leave_one_position_out(differences(x, y), seen)
    return dict(seed=seed, scores=scores, omitted=positions)


def main():
    args = arguments()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(audit, [(s, args.switches, args.out) for s in args.seeds]))
    means = {k: float(np.mean([r['scores'][k]['held_out'] for r in rows]))
             for k in rows[0]['scores']}
    omitted = [v for r in rows for v in r['omitted']]
    means['omitted_position'] = float(np.mean([v['accuracy'] for v in omitted]))
    means['brightness_ties'] = float(np.mean([r['scores']['zero_sum']['brightness_tie_pct']
                                             for r in rows]))
    print('Group agreement and controls', means, flush=True)
    report = dict(held_out_per_seed=128 * 16 * 4, omitted_fits=len(omitted), means=means,
                  runs=rows)
    (args.out/'audit.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
