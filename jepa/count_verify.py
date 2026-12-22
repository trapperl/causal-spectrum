"""Recheck the primary scores from saved projections and centers without refitting."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .count_experiment import (COUNTS, LEVELS, N_TRAIN, arguments, observations,
                               summarize)
from .count_groups import Partition
from .count_metrics import score
from .discovery import hidden
from .model import JEPA


def load_model(weights, count, index, space):
    key = f'{count}_{index}_{space}_'
    return Partition(weights[key+'mean'], weights[key+'basis'], weights[key+'centers'],
                     0., 0., weights[key+'eigenvalues'])


def check(job):
    switches, out, seed, display, rows = job
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    with np.load(out / f'{seed}-{display}.npz', allow_pickle=False) as weights:
        for count in COUNTS:
            rest, clean, noise, truth = observations(seed, display, count)
            base = hidden(teacher, rest)
            for index, sigma in enumerate(LEVELS):
                raw = clean + sigma*noise
                latent = hidden(teacher, rest + raw.astype(np.float32)) - base
                for space, x in [('hidden', latent), ('pixels', raw)]:
                    model = load_model(weights, count, index, space)
                    row = rows[count, sigma, space]
                    if model.count != row['predicted'] or model.basis.shape[1] != row['rank']:
                        raise ValueError('Model dimensions differ from recorded results')
                    estimates = model.predict(x)
                    result = score(truth[:N_TRAIN], truth[N_TRAIN:],
                                   estimates[:N_TRAIN], estimates[N_TRAIN:])
                    for k, value in result.items():
                        if not np.isclose(row[k], value, atol=1e-9, rtol=0.):
                            raise ValueError((seed, display, count, sigma, space, k, value, row[k]))
    return len(rows)


def main():
    args = arguments()
    report = json.loads((args.out/'counts.json').read_text())
    if json.loads(json.dumps(summarize(report['runs']))) != report['summary']:
        raise ValueError('Summary does not match recorded rows')
    jobs = []
    for seed in args.seeds:
        for display in range(4):
            rows = {(r['outcomes'], r['noise'], r['space']): r for r in report['runs']
                    if r['seed'] == seed and r['display'] == display}
            jobs.append((args.switches, args.out, seed, display, rows))
    with ProcessPoolExecutor(args.workers) as pool:
        print('Verified saved partitions and held-out scores:', sum(pool.map(check, jobs)))


if __name__ == '__main__':
    main()
