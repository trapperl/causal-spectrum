"""Exploratory training of new relay predictors on frozen four-switch features."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .model import ARMS
from .relay import ARCHITECTURES, Relay, relay_batch
from .relay_evaluate import fit_probes, score, summarize
from .train import BATCH, LR, SEEDS, STEPS
from .world import panel, split_layouts


class FrozenRelay(Relay):
    """Only the action parameters participate in the inherited Adam update."""
    def __init__(self, seed, source, common_teacher):
        super().__init__(seed)
        self.source = source
        self.teacher = common_teacher
        for key in common_teacher:
            del self.params[key], self.m[key], self.v[key]

    def encode(self, history):
        return self.source.encode(history)


def transfer_layouts():
    # Leave the original splits and the 128 frozen-probe layouts untouched.
    codes = np.random.default_rng(104729).permutation(16**4)[512:640]
    return (codes[:, None] // (16 ** np.arange(4))) % 16


def digest(arrays):
    h = sha256()
    for a in arrays.values():
        h.update(a)
    return h.hexdigest()


def one_seed(job):
    root, dest, seed, evaluate_only = job
    encoders = {a: Relay.load(root / f'{seed}-{a}' / 'step-320.npz') for a in ARMS}
    teacher = encoders['baseline'].teacher
    models = {(arch, arm): FrozenRelay(seed, encoders[arm], teacher)
              for arch in ARCHITECTURES for arm in ARMS}
    init = {digest(m.params) for m in models.values()}
    assert len(init) == 1
    before = {arm: digest(m.params) for arm, m in encoders.items()}
    teacher_hash = digest(teacher)
    stream = sha256()
    rng = np.random.default_rng(seed + 10000)
    layouts = split_layouts()['train']
    for step in range(STEPS):
        x, y, paths = relay_batch(rng, layouts, BATCH)
        for a in (x, y, paths):
            stream.update(a)
        if evaluate_only:
            continue
        target = encoders['baseline'].targets(y)
        for arm, source in encoders.items():
            z = source.encode(x)[0]
            for arch in ARCHITECTURES:
                model = models[arch, arm]
                loss, grad, _ = model.head_grad(z, target, paths, arch)
                if not np.isfinite(loss):
                    raise FloatingPointError((seed, step, arch, arm))
                model.update(grad, LR, 1.)
    assert before == {arm: digest(m.params) for arm, m in encoders.items()}
    assert teacher_hash == digest(teacher)
    test = panel(transfer_layouts(), 7009)
    train = panel(layouts, 7008)
    reports = []
    for (arch, arm), model in models.items():
        path = dest / f'{seed}-{arch}-{arm}.npz'
        if evaluate_only:
            with np.load(path, allow_pickle=False) as heads:
                for key, param in model.params.items():
                    param[:] = heads[key]
        else:
            np.savez(path, **model.params)
        probes = fit_probes(model, train)
        scored = score(model, arch, test, probes)
        reports.append(dict(seed=seed, architecture=arch, arm=arm, steps=STEPS,
                            checkpoints=[STEPS], trainable=sum(a.size for a in model.params.values()),
                            input_sha256=stream.hexdigest(), init_sha256=next(iter(init)),
                            teacher_sha256=teacher_hash, source_sha256=before[arm],
                            scores={str(STEPS): dict(test=scored)}))
        print(seed, arch, arm, round(scored['held_out_pct'], 3), flush=True)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--out', type=Path, default=Path('runs/transfer'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Reload the saved heads and recompute the scores without training')
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        groups = pool.map(one_seed, [(args.switches, args.out, s, args.evaluate_only)
                                     for s in SEEDS])
        runs = [r for group in groups for r in group]
    report = dict(seeds=SEEDS, steps=STEPS, batch=BATCH, lr=LR, train_seed=7008, test_seed=7009,
                  teacher='frozen four-switch baseline per seed', test_layouts=128,
                  mean_test=summarize(runs), runs=runs)
    name = 'rescored.json' if args.evaluate_only else 'transfer.json'
    (args.out/name).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
