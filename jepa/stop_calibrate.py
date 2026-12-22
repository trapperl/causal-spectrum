"""Learn the stopping threshold from repeatability, without simulator labels."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .count_groups import discover
from .model import JEPA
from .stop_policy import calibration_target, learn_threshold
from .stop_world import LEVELS, N, arguments, prefixes, scene

CALIBRATION_PHASE = 84011


def run(job):
    switches, seed, display, count = job
    teacher = JEPA.load(switches/f'{seed}-baseline'/'step-320.npz')
    kind = 'regular' if count else 'continuous'
    rest, changes, _, key = scene(seed, display, kind, count, CALIBRATION_PHASE)
    rows = []
    for level in LEVELS:
        def repeat(channel):
            rng = np.random.default_rng(key+[channel])
            return prefixes(teacher, rest[:N], changes[:N], level, rng)

        # Reference views are disjoint from every proposal, including step 8.
        _, future = list(repeat(2))[-1]
        reference = discover(future)
        reference_labels = reference.predict(future)
        for views, features in repeat(1):
            candidate = discover(features)
            result = calibration_target(candidate, features, reference, reference_labels)
            rows.append(dict(seed=seed, display=display, views=views, **result))
    return rows


def main():
    args = arguments()
    jobs = [(args.switches, s, i%4, k) for i, s in enumerate(args.seeds) for k in (2, 5, 7, None)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for group in pool.map(run, jobs) for r in group]
    fit = learn_threshold(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(seeds=args.seeds, fit=fit, records=rows)
    (args.out/'calibration.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
    print(fit)


if __name__ == '__main__':
    main()
