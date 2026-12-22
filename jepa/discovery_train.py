"""Train matched selector predictors with discovered and reference groups."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .curriculum import CHECKPOINTS, Selector, batch
from .discovery import Groups, differences
from .model import JEPA
from .relay_transfer import digest
from .separation import context_delta, separation_loss
from .train import BATCH, LR, SEEDS, STEPS
from .world import observed_effects

METHODS = ('brightness', 'graph', 'hidden', 'latent', 'latent_head', 'shuffled', 'plain')


def source_models(switches, out, seed):
    folder = out / str(seed)
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    reference = JEPA.load(switches / f'{seed}-spectral' / 'step-320.npz')
    graph = JEPA.load(folder/'graph-encoder.npz')
    latent = JEPA.load(folder/'latent-encoder.npz')
    hidden = JEPA.load(folder/'hidden-encoder.npz')
    return dict(brightness=reference, graph=graph, hidden=hidden, latent=latent, latent_head=graph,
                shuffled=graph, plain=graph), teacher


def load_groups(folder):
    groups = {}
    for name in ('graph', 'latent', 'hidden'):
        with np.load(folder/f'{name}-groups.npz', allow_pickle=False) as f:
            groups[name] = Groups(f['weights'], f['bias'], [])
    return groups


def automatic_codes(estimators, teacher, x, y, paths):
    # Paths may share the same display, independently of their column index.
    displays = paths[:, 3]
    return {name: estimator.assign(differences(x, y, teacher, name),
                                   displays) for name, estimator in estimators.items()}


def group_contrast(target, codes):
    valid = np.ptp(codes, axis=0) > 0
    if valid.all():
        return context_delta(target, codes)
    contrast = np.zeros_like(target)
    if valid.any():
        contrast[:, valid] = context_delta(target[:, valid], codes[:, valid])
    return contrast


def train_seed(job):
    seed, switches, out = job
    folder = out / str(seed)
    encoders, teacher = source_models(switches, out, seed)
    pretrain = json.loads((folder/'pretrain.json').read_text())
    groups = load_groups(folder)
    rng = np.random.default_rng(94300 + seed)
    stream = sha256()

    def fingerprints():
        return {**{key: digest(model.params) for key, model in encoders.items()},
                'teacher': digest(teacher.teacher)}

    frozen = fingerprints()
    heads = {name: Selector(seed) for name in METHODS}
    init = {digest(h.params) for h in heads.values()}
    if len(init) != 1:
        raise ValueError('Unmatched initial heads')
    runs = {name: dict(checkpoints={}, skipped=0) for name in METHODS}
    for index in range(STEPS):
        x, y, paths = batch(seed, index)
        h = sha256()
        for a in (x, y, paths):
            h.update(a)
        stream.update(h.digest())
        target = teacher.targets(y)
        codes = automatic_codes(groups, teacher, x, y, paths)
        codes['latent_head'] = codes['latent']
        codes['shuffled'] = rng.permuted(codes['graph'], axis=0)
        # Only the reference arm uses the hand-written rule.
        codes['brightness'] = observed_effects(x, y)
        features = {enc: enc.encode(x)[0] for enc in dict.fromkeys(encoders.values())}
        for name, head in heads.items():
            objective = None
            if name != 'plain':
                runs[name]['skipped'] += int((np.ptp(codes[name], axis=0) == 0).sum())
                delta = group_contrast(target, codes[name])
                objective = partial(separation_loss, delta=delta.swapaxes(0, 1))
            loss, grad, _ = head.head_grad(features[encoders[name]], target, paths, objective)
            if not np.isfinite(loss):
                raise FloatingPointError((seed, name, index))
            head.update(grad, LR, 1.)
            if index + 1 in CHECKPOINTS:
                step = index + 1
                np.savez(folder/f'{name}-{step}.npz', **head.params)
                runs[name]['checkpoints'][str(step)] = digest(head.params)
    if frozen != fingerprints():
        raise ValueError('Frozen parameters changed')
    report = dict(seed=seed, lr=LR, batch=BATCH, steps=STEPS, pretrain=pretrain,
                  numpy=np.__version__, frozen=frozen, init_sha256=next(iter(init)),
                  input_sha256=stream.hexdigest(), runs=runs)
    (folder/'training.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(seed, len(heads), 'heads trained', flush=True)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--out', type=Path, default=Path('runs/discovery'))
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
