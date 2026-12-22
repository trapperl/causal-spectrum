"""Follow-up at the highest noise level. Pool repeated hidden observations."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .count_experiment import N_TRAIN, arguments, observations
from .count_groups import discover
from .count_metrics import score
from .discovery import hidden
from .model import JEPA

VIEWS = (1, 2, 4)
CASES = (3, 4, 8)
SIGMA = .5


def run(job):
    switches, seed, display = job
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    rows = []
    for count in CASES:
        # New symbols, backgrounds, response draws and noise. All view counts
        # share the same events and use the prefix of one noise stream.
        rest, change, first_noise, truth = observations(seed+2000, display, count)
        rng = np.random.default_rng([seed, display, 7467])
        base = hidden(teacher, rest)
        total = np.zeros_like(base, dtype=np.float64)
        for frames in range(1, max(VIEWS)+1):
            noise = first_noise if frames == 1 else rng.standard_normal(first_noise.shape)
            total += hidden(teacher, rest+(change+SIGMA*noise).astype(np.float32)) - base
            if frames not in VIEWS:
                continue
            x = total/frames
            model = discover(x[:N_TRAIN])
            a, b = model.predict(x[:N_TRAIN]), model.predict(x[N_TRAIN:])
            rows.append(dict(seed=seed, display=display, views=frames, outcomes=count,
                             predicted=model.count, rank=model.basis.shape[1],
                             **score(truth[:N_TRAIN], truth[N_TRAIN:], a, b)))
    return rows


def main():
    args = arguments()
    jobs = [(args.switches, s, d) for s in args.seeds for d in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for group in pool.map(run, jobs) for r in group]
    summary = []
    for count in CASES:
        for views in VIEWS:
            trials = [r for r in rows if r['views']==views and r['outcomes']==count]
            line = dict(outcomes=count, views=views, trials=len(trials),
                        guesses=dict(sorted(Counter(r['predicted'] for r in trials).items())),
                        hits=sum(r['predicted']==count for r in trials),
                        ari=float(np.mean([r['ari'] for r in trials])),
                        accuracy=float(np.mean([r['accuracy'] for r in trials])))
            summary.append(line)
            print(line)
    args.out.mkdir(exist_ok=True, parents=True)
    report = dict(seeds=args.seeds, noise=SIGMA, summary=summary, runs=rows)
    (args.out/'views.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
