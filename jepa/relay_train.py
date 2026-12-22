"""Train the delayed relay. Run as python -m jepa.relay_train."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import time

import numpy as np

from .model import ARMS, response_kernel
from .relay import ARCHITECTURES, Relay, relay_batch
from .train import BATCH, EMA, LR, SEEDS, STEPS, STRENGTH
from .world import observed_effects, split_layouts


def train(job):
    root, seed, architecture, arm, steps = job
    out = root / architecture / f'{seed}-{arm}'
    out.mkdir(parents=True, exist_ok=True)
    model = Relay(seed)
    init = hashlib.sha256()
    for param in model.params.values():
        init.update(param)
    digest = hashlib.sha256()
    layouts = split_layouts()['train']
    rng = np.random.default_rng(seed + 10000)
    strength = 0. if arm == 'baseline' else STRENGTH
    report = dict(seed=seed, architecture=architecture, arm=arm, steps=steps,
                  init_sha256=init.hexdigest(), batch=BATCH, numpy=np.__version__,
                  trainable=sum(x.size for x in model.params.values()),
                  ema=EMA, lr=LR, strength=strength, curve=[],
                  checkpoints=sorted({max(1, steps // 4), steps}))
    start = time.perf_counter()
    losses = []
    for step in range(1, steps+1):
        x, y, paths = relay_batch(rng, layouts, BATCH)
        for a in (x, y, paths):
            digest.update(a)
        target = model.targets(y)
        kernel = response_kernel(observed_effects(x, y), arm) if strength else None
        pred, aux, grad = model.loss_grad(x, target, paths, architecture, kernel, strength)
        if not np.isfinite(pred + aux):
            raise FloatingPointError((job, step))
        model.update(grad, LR, EMA)
        losses.append((pred, aux))
        if step % 20 == 0 or step == steps:
            a, b = np.mean(losses, axis=0)
            report['curve'].append(dict(step=step, prediction=round(float(a), 7),
                                        auxiliary=round(float(b), 7)))
            losses.clear()
        if step in report['checkpoints']:
            model.save(out / f'step-{step}.npz')
    report.update(input_sha256=digest.hexdigest(), seconds=round(time.perf_counter()-start, 2))
    (out / 'training.json').write_text(json.dumps(report, indent=2)+'\n')
    print(seed, architecture, arm, report['seconds'], digest.hexdigest()[:10], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/relay'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--steps', type=int, default=STEPS)
    args = parser.parse_args()
    if (args.steps <= 0 or args.workers <= 0 or min(args.seeds) < 0
            or len(args.seeds) != len(set(args.seeds))):
        parser.error('Use positive steps and workers and unique nonnegative seeds')
    jobs = [(args.out, seed, arch, arm, args.steps)
            for seed in args.seeds for arch in ARCHITECTURES for arm in ARMS]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(train, jobs))


if __name__ == '__main__':
    main()
