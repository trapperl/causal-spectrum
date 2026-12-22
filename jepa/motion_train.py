"""Paired observations for motion learning and held-out, externally scored forecasts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

from .discovery import hidden
from .model import JEPA
from .motion_learn import distance, fit, polar, select
from .motion_world import move
from .train import SEEDS
from .world import split_layouts, train_batch

BASIC = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))
ALL = tuple(product(range(4), range(2), range(2)))
SPACES = ('pixels', 'hidden', 'random', 'target')
OFFSET = np.array([r * 16 + c for r in range(2, 6) for c in range(2, 6)])


def signal(rng, n):
    a = rng.normal(size=(n, 16))
    a -= a.mean(1, keepdims=True)
    a *= 2 / np.linalg.norm(a, axis=1, keepdims=True)
    x = np.zeros((n, 256), np.float32)
    start = rng.choice([0, 8, 128, 136], size=(n, 1))
    x[np.arange(n)[:, None], start + OFFSET] = a
    return x


def observe(teacher, untrained, rng, changes, split):
    rest = train_batch(rng, split_layouts()[split], len(changes))[0][:, -1]
    active = rest + changes
    return dict(pixels=changes, hidden=hidden(teacher, active) - hidden(teacher, rest),
                random=hidden(untrained, active) - hidden(untrained, rest),
                target=teacher.targets(active) - teacher.targets(rest))


def examples(teacher, untrained, seed):
    rng = np.random.default_rng([94611, seed])
    actions = list(BASIC) * 6
    rng.shuffle(actions)
    x, y = [], []
    for code in actions:
        z = signal(rng, 384)
        x.append(observe(teacher, untrained, rng, z, 'train'))
        y.append(observe(teacher, untrained, rng, move(z, *code), 'train'))
    return [{k: np.stack([bag[k] for bag in side]) for k in SPACES} for side in (x, y)]


def oracle(teacher, model, space):
    """Programmed operators in the very same coordinates, never used for fitting."""
    p = model.projection
    if space != 'pixels':
        p = teacher.teacher['w'].reshape(4, 256, -1).sum(0).astype(float) @ p
    frames = np.zeros((64, 256))
    for i, start in enumerate([0, 8, 128, 136]):
        frames[16*i:16*i+16, start + OFFSET] = np.eye(16) - 1/16
    ref = frames @ p
    return np.stack([polar(ref.T @ (move(frames, *code) @ p)) for code in ALL])


def names(ops, programmed):
    # For diagnostics only. An unmatched operator does not count as a recovered action.
    d = np.array([distance(programmed, q) for q in ops])
    return np.where(d.min(1) <= .25, d.argmin(1), -1)


def decoder(x, raw, model):
    # A supervised linear readout for common units. No target transformations here.
    z = x.reshape(-1, x.shape[-1]) @ model.projection
    return np.linalg.lstsq(z, raw.reshape(-1, 256), rcond=None)[0]


def forecast(teacher, untrained, seed, models, decoders):
    """One independent demonstration per trial. The outcome of the test case is hidden."""
    rng = np.random.default_rng([94612, seed])
    result = {}
    for code in (*ALL, None):
        def apply(x):
            if code is None:
                # Stress test after the main trials. A one-pixel shift is outside
                # the fitted action family and the centered support of the readout.
                return np.roll(x.reshape(-1, 16, 16), 1, axis=2).reshape(x.shape)
            return move(x, *code)
        n = 128
        demo, current = signal(rng, n), signal(rng, n)
        before = observe(teacher, untrained, rng, demo, 'test')
        after = observe(teacher, untrained, rng, apply(demo), 'test')
        truth = apply(current).astype(float)
        for sigma in (0., .10, .25):
            observed = current + sigma * rng.standard_normal(current.shape, dtype=np.float32)
            views = observe(teacher, untrained, rng, observed, 'test')
            family = 'off_grid' if code is None else 'seen' if code in BASIC else 'new'
            tag = family + '_' + str(sigma)
            bag = result.setdefault(tag, {})
            predictions = {'copy': observed, 'program': apply(observed)}
            for name, model in models.items():
                w, ops = model.projection, model.operators
                j = select(before[name] @ w, after[name] @ w, ops)
                z = views[name] @ w
                pred = (z[:, None] @ ops[j])[:, 0]
                predictions[name] = pred @ decoders[name]
                predictions[name+'_copy'] = z @ decoders[name]
                predictions[name+'_program'] = apply(predictions[name+'_copy'])
            for name, pred in predictions.items():
                scale = np.linalg.norm(truth, axis=1) * np.linalg.norm(pred.astype(float), axis=1)
                score = (truth * pred).sum(1) / np.maximum(scale, 1.e-12)
                row = bag.setdefault(name, dict(n=0, cosine_sum=0., relative_sse=0.))
                row['n'] += n
                row['cosine_sum'] += float(score.astype(float).sum())
                row['relative_sse'] += float(((truth - pred).astype(float)**2).sum()/4)
    return result


def train(job):
    switches, out, seed = job
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    untrained = JEPA(seed)
    x, y = examples(teacher, untrained, seed)
    models, decoders, stats = {}, {}, {}
    rng = np.random.default_rng([94613, seed])
    perm = np.stack([rng.permutation(x['pixels'].shape[1]) for _ in x['pixels']])
    mixed_idx = rng.permutation(perm.size)
    for name in SPACES:
        model = fit(x[name], y[name])
        models[name] = model
        decoders[name] = decoder(x[name], x['pixels'], model)
        meta = dict(rank=model.projection.shape[1], sizes=model.repeats.tolist(),
                    maps=len(model.operators), capped=model.capped)
        if name in ('pixels', 'hidden'):
            model.save(out / f'{seed}-{name}.npz')
            shuffled = fit(x[name], y[name][np.arange(len(perm))[:, None], perm])
            meta['shuffled_maps'] = len(shuffled.operators)
            meta['shuffled_groups'] = len(shuffled.primitive)
            def mix(a):
                return a.reshape(-1, a.shape[-1])[mixed_idx].reshape(a.shape)
            mixed = fit(mix(x[name]), mix(y[name]))
            meta['mixed_groups'] = len(mixed.primitive)
            meta['mixed_maps'] = len(mixed.operators)
            meta['mixed_capped'] = mixed.capped
            programmed = oracle(teacher, model, name)
            labels = names(model.operators, programmed)
            meta['recognized'] = len(set(labels) - {-1})
            meta['worst_distance'] = float(max(distance(programmed, q).min() for q in model.operators))
        stats[name] = meta
    f = forecast(teacher, untrained, seed, models, decoders)
    print(seed, stats, flush=True)
    return dict(seed=seed, fit=stats, forecasts=f)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--switches', type=Path, default=Path('runs/switches'))
    p.add_argument('--out', type=Path, default=Path('runs/motion'))
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(train, [(args.switches, args.out, s) for s in SEEDS]))
    (args.out/'training.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')
