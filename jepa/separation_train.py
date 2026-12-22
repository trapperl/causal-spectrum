"""Train the selector with matched controls for the separation loss."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .curriculum import CHECKPOINTS, TRAIN_PATHS, Selector
from .curriculum_train import fingerprints, sources
from .model import ARMS, DIM
from .relay_transfer import digest
from .separation import (METHODS, SINGLE, TEMPERATURE, WEIGHT, Directions,
                         paired_batch, separation_loss)
from .train import BATCH, LR, SEEDS
from .world import observed_effects


def prepare(seed, encoders):
    data, hashes, seen = [], {64: sha256(), 128: sha256()}, set()
    directions = Directions(DIM)
    for index in range(320):
        x, future, paths = paired_batch(seed, index)
        for n, stream in hashes.items():
            h = sha256()
            for a in (x[:n], future[:n], paths):
                h.update(a)
            stream.update(h.digest())
        seen.update(map(tuple, paths))
        effects = observed_effects(x, future)
        if not np.array_equal(effects[:BATCH], -effects[BATCH:]):
            raise ValueError('The paired observations must have opposite outcomes')
        # Keep original and reversed observations in separate encoder calls
        # to reproduce the numerical path of the earlier 64-history batches.
        z = {a: np.concatenate([m.encode(part)[0] for part in np.split(x, 2)])
             for a, m in encoders.items()}
        y = np.concatenate([encoders['baseline'].targets(part) for part in np.split(future, 2)])
        directions.add(y[:BATCH] - y[BATCH:], effects[:BATCH], paths)
        data.append((z, y, paths, effects))
    if seen != set(map(tuple, TRAIN_PATHS)):
        raise ValueError('Training path coverage changed')
    return data, directions, {n: h.hexdigest() for n, h in hashes.items()}


def train_seed(job):
    seed, switches, out = job
    directory = out / str(seed)
    directory.mkdir(exist_ok=True, parents=True)
    encoders = sources(switches, seed)
    frozen = fingerprints(encoders)
    data, directions, streams = prepare(seed, encoders)
    stats = directions.fit()
    print(seed, 'ready', flush=True)
    runs = {}
    init = None
    for method in METHODS:
        n = BATCH if method in SINGLE else BATCH * 2
        models = {a: Selector(seed) for a in ARMS}
        runs[method] = {}
        windows = {}
        for arm, model in models.items():
            signature = digest(model.params)
            init = init or signature
            if init != signature:
                raise ValueError('Unmatched initial parameters')
            runs[method][arm] = dict(batch=n, input_sha256=streams[n], checkpoints={},
                                     mean_loss_80=[])
            windows[arm] = []
        for step, (z, y, paths, effects) in enumerate(data, 1):
            target = y[:n]
            delta = directions.direction(method, target, effects[:n], paths)
            objective = (None if delta is None else
                         partial(separation_loss, delta=delta.swapaxes(0, 1)))
            for arm, model in models.items():
                run = runs[method][arm]
                loss, grad, _ = model.head_grad(z[arm][:n], target, paths, objective)
                if not np.isfinite(loss):
                    raise FloatingPointError((seed, arm, method, step))
                model.update(grad, LR, 1.)
                windows[arm].append(loss)
                if step % 80 == 0:
                    run['mean_loss_80'].append(round(float(np.mean(windows[arm])), 8))
                    windows[arm].clear()
                if step in CHECKPOINTS:
                    np.savez(directory/f'{method}-{arm}-{step}.npz', **model.params)
                    run['checkpoints'][str(step)] = digest(model.params)
        print(seed, method, 'complete', flush=True)
    if frozen != fingerprints(encoders):
        raise ValueError('Frozen parameters changed')
    report = dict(seed=seed, lr=LR, temperature=TEMPERATURE, weight=WEIGHT,
                  numpy=np.__version__, directions=stats, schedule='easy_first',
                  trainable=sum(p.size for p in models['baseline'].params.values()),
                  init_sha256=init, frozen=frozen, runs=runs)
    (directory/'training.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--out', type=Path, default=Path('runs/separation'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    if args.workers < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use a positive worker count and unique nonnegative seeds')
    return args


if __name__ == '__main__':
    args = arguments()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(train_seed, [(s, args.switches, args.out) for s in args.seeds]))
