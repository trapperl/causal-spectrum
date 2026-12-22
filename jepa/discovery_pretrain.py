"""Repeat spectral four-switch training with learned groups and no label readout."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

import numpy as np

from .discovery import differences, infer
from .model import JEPA, response_kernel
from .train import BATCH, EMA, LR, STEPS, STRENGTH
from .world import split_layouts, train_batch


def train_seed(job):
    seed, switches, out = job
    folder = out / str(seed)
    folder.mkdir(exist_ok=True, parents=True)
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    estimators = infer(seed, teacher)
    models = {name: JEPA(seed) for name in estimators}
    info = {key: dict(displays=est.info, skipped=0) for key, est in estimators.items()}
    for key, est in estimators.items():
        est.save(folder/f'{key}-groups.npz')
    rng = np.random.default_rng(seed + 10000)
    layouts = split_layouts()['train']
    stream = sha256()
    for step in range(1, STEPS+1):
        x, y = train_batch(rng, layouts, BATCH)
        stream.update(x)
        stream.update(y)
        for name, model in models.items():
            changes = differences(x, y, teacher, name)
            codes = estimators[name].assign(changes, np.arange(y.shape[1]))
            valid = np.ptp(codes, axis=0) > 0
            info[name]['skipped'] += int((~valid).sum())
            kernel = response_kernel(codes[:, valid], 'spectral') if valid.any() else None
            pred, aux, grad = model.loss_grad(x, model.targets(y), kernel, STRENGTH)
            if not np.isfinite(pred + aux):
                raise FloatingPointError((seed, name, step))
            model.update(grad, LR, EMA)
        if step % 160 == 0:
            print(seed, 'pretraining step', step, flush=True)
    for name, model in models.items():
        model.save(folder/f'{name}-encoder.npz')
    log = dict(input_sha256=stream.hexdigest(), seed=seed, steps=STEPS, groups=info)
    (folder/'pretrain.json').write_text(json.dumps(log, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    from .discovery_train import arguments
    args = arguments()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(train_seed, [(s, args.switches, args.out) for s in args.seeds]))
