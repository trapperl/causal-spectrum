"""Train the paired comparison. Run from the repository root as a module."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from .model import ARMS, JEPA, response_kernel
from .world import observed_effects, split_layouts, train_batch


SEEDS = (11, 22, 33, 44, 55)
BATCH = 64
LR = 0.0006
EMA = 0.995
STRENGTH = 0.25
STEPS = 320


def train_job(job):
    directory, seed, arm, steps = job
    model = JEPA(seed)
    rng = np.random.default_rng(seed + 10000)
    layouts = split_layouts()['train']
    out = Path(directory) / f'{seed}-{arm}'
    out.mkdir(parents=True, exist_ok=True)
    initial = hashlib.sha256()
    for a in model.params.values():
        initial.update(a)
    digest = hashlib.sha256()
    report = dict(seed=seed, arm=arm, steps=steps, batch=BATCH, lr=LR, ema=EMA,
                  strength=STRENGTH if arm != 'baseline' else 0.,
                  init_sha256=initial.hexdigest(), numpy=np.__version__,
                  trainable=sum(a.size for a in model.params.values()),
                  teacher=sum(a.size for a in model.teacher.values()),
                  checkpoints=sorted({max(1, steps // 4), steps}), curve=[])
    since = time.perf_counter()
    window = []
    for step in range(1, steps + 1):
        history, future = train_batch(rng, layouts, BATCH)
        digest.update(history)
        digest.update(future)
        target = model.targets(future)
        kernel = None
        if arm != 'baseline':
            kernel = response_kernel(observed_effects(history, future), arm)
        pred, aux, grad = model.loss_grad(history, target, kernel, report['strength'])
        if not np.isfinite(pred + aux):
            raise FloatingPointError(f'{seed} {arm} step {step}')
        model.update(grad, LR, EMA)
        window.append((pred, aux))
        if step % 20 == 0 or step == steps:
            averages = np.mean(window, axis=0)
            report['curve'].append(dict(step=step, prediction=round(float(averages[0]), 7),
                                        auxiliary=round(float(averages[1]), 7)))
            window.clear()
        if step in report['checkpoints']:
            model.save(out / f'step-{step}.npz')
    report['input_sha256'] = digest.hexdigest()
    report['seconds'] = round(time.perf_counter() - since, 2)
    (out / 'training.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"{seed:2d} {arm:8s} {report['seconds']:6.2f}s  input={digest.hexdigest()[:10]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/switches'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    args = parser.parse_args()
    if args.steps < 1 or args.workers < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use positive steps and workers, and distinct seeds.')
    if os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        print('For reproducible CPU runs set OPENBLAS_NUM_THREADS=1 before starting.')
    jobs = [(args.out, seed, arm, args.steps) for seed in args.seeds for arm in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(train_job, jobs))


if __name__ == '__main__':
    main()
