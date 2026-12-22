"""Train selector heads against a common frozen teacher on matched schedules."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .curriculum import CHECKPOINTS, TRAIN_PATHS, Selector, batch, orders
from .model import ARMS
from .relay import Relay
from .relay_transfer import digest
from .train import BATCH, LR, SEEDS


def sources(switches, seed):
    return {arm: Relay.load(switches / f'{seed}-{arm}' / 'step-320.npz') for arm in ARMS}


def fingerprints(encoders):
    return {**{arm: digest(m.params) for arm, m in encoders.items()},
            'teacher': digest(encoders['baseline'].teacher)}


def prepare(seed, encoders):
    """Cache each batch once so matched schedules replay identical tensors."""
    data, hashes, seen = {}, {}, set()
    for index in range(320):
        for balanced in ([False, True] if index < 160 else [False]):
            x, future, paths = batch(seed, index, balanced)
            z = {arm: source.encode(x)[0] for arm, source in encoders.items()}
            target = encoders['baseline'].targets(future)
            key = (index, balanced)
            data[key] = z, target, paths
            h = sha256()
            for a in (x, future, paths):
                h.update(a)
            hashes[key] = h.digest()
            seen.update(map(tuple, paths))
    if seen != set(map(tuple, TRAIN_PATHS)):
        raise ValueError('Training path coverage changed')
    return data, hashes


def train_seed(job):
    seed, switches, out = job
    directory = out / str(seed)
    directory.mkdir(exist_ok=True, parents=True)
    encoders = sources(switches, seed)
    frozen = fingerprints(encoders)
    data, hashes = prepare(seed, encoders)
    print(f'Seed {seed} prepared', flush=True)
    schedules = {}
    init = None
    for name, indices in orders(seed).items():
        keys = [(int(i), name == 'direct' and i < 160) for i in indices]
        stream = [hashes[k] for k in keys]
        runs = {}
        schedules[name] = dict(input_sha256=sha256(b''.join(stream)).hexdigest(),
                               sorted_sha256=sha256(b''.join(sorted(stream))).hexdigest(),
                               suffix_sha256=sha256(b''.join(stream[160:])).hexdigest(), runs=runs)
        for arm in ARMS:
            model = Selector(seed)
            signature = digest(model.params)
            init = init or signature
            if init != signature:
                raise ValueError('Unmatched initial parameters')
            losses, checkpoints = [], {}
            runs[arm] = dict(checkpoints=checkpoints, mean_loss_80=[])
            for step, key in enumerate(keys, 1):
                z, target, paths = data[key]
                loss, grad, _ = model.head_grad(z[arm], target, paths)
                if not np.isfinite(loss):
                    raise FloatingPointError((seed, name, arm, step))
                model.update(grad, LR, 1.)
                losses.append(loss)
                if step % 80 == 0:
                    runs[arm]['mean_loss_80'].append(round(float(np.mean(losses)), 8))
                    losses.clear()
                if step in CHECKPOINTS:
                    np.savez(directory / f'{name}-{arm}-{step}.npz', **model.params)
                    checkpoints[str(step)] = digest(model.params)
        print(seed, name, 'complete', flush=True)
    if frozen != fingerprints(encoders):
        raise ValueError('Frozen parameters changed')
    if len({s['sorted_sha256'] for k, s in schedules.items() if k != 'direct'}) != 1:
        raise ValueError('Different examples in the order comparison')
    if len({s['suffix_sha256'] for s in schedules.values()}) != 1:
        raise ValueError('Final batches differ')
    report = dict(seed=seed, batch=BATCH, lr=LR, numpy=np.__version__,
                  trainable=sum(p.size for p in model.params.values()), init_sha256=init,
                  frozen=frozen, schedules=schedules)
    (directory/'training.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--out', type=Path, default=Path('runs/curriculum'))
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
