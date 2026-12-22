"""Exploratory check of the change from step 160 to 320 on new layouts."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .curriculum import CHECKPOINTS, SCHEDULES, TEST_PATHS, Selector, outcomes
from .curriculum_train import arguments, fingerprints, sources
from .evaluate import percent, ridge
from .model import ARMS
from .relay_transfer import digest
from .world import STATES, panel, split_layouts


def new_layouts():
    codes = np.random.default_rng(104729).permutation(16**4)[768:896]
    return (codes[:, None] // (16 ** np.arange(4))) % 16


def fit_readout(teacher):
    _, candidates = panel(split_layouts()['train'], 7012)
    embeddings = teacher.targets(candidates)
    labels = np.tile([-1., 1.], len(candidates))
    fits = [ridge(embeddings[:, :, k].reshape(len(labels), -1), labels) for k in range(4)]
    return np.stack([w for w, _ in fits]), np.array([b for _, b in fits])


def measure(prediction, teacher_targets, readout):
    paths = TEST_PATHS
    display = paths[:, 3]
    hard = STATES[:, paths[:, 1]] != STATES[:, paths[:, 2]]
    sign = outcomes(STATES, paths)
    weights, bias = readout
    pred = prediction.reshape(len(teacher_targets), len(STATES), len(paths), -1)
    linear = np.einsum('nspd,pd->nsp', pred, weights[display]) + bias[display]
    cos = np.einsum('nspd,ncpd->nspc', pred, teacher_targets[:, :, display])
    signed = (cos[..., 1] - cos[..., 0]) * sign
    yes = np.where(sign > 0, cos[..., 1], cos[..., 0])
    no = np.where(sign > 0, cos[..., 0], cos[..., 1])
    return dict(choice=percent(signed[:, hard]), calibrated=percent((linear*sign)[:, hard]),
                correct_cosine=float(yes[:, hard].mean()), other_cosine=float(no[:, hard].mean()),
                margin=float(signed[:, hard].mean()))


def one_seed(job):
    seed, switches, out = job
    folder = out / str(seed)
    log = json.loads((folder/'training.json').read_text())
    encoders = sources(switches, seed)
    if seed != log['seed'] or log['frozen'] != fingerprints(encoders):
        raise ValueError('Incorrect frozen models')
    teacher = encoders['baseline']
    readout = fit_readout(teacher)
    hist, candidates = panel(new_layouts(), 7013)
    targets = teacher.targets(candidates)
    model = Selector(seed)
    records = []
    for arm in ARMS:
        z = encoders[arm].encode(hist)[0]
        for name in SCHEDULES:
            for step in CHECKPOINTS:
                with np.load(folder / f'{name}-{arm}-{step}.npz', allow_pickle=False) as f:
                    for k, a in model.params.items():
                        a[:] = f[k]
                expected = log['schedules'][name]['runs'][arm]['checkpoints'][str(step)]
                if digest(model.params) != expected:
                    raise ValueError('Head mismatch')
                result = measure(model.predict_paths(z, TEST_PATHS), targets, readout)
                records.append(dict(seed=seed, arm=arm, schedule=name, step=step, scores=result))
    return records


def main():
    args = arguments()
    with ProcessPoolExecutor(args.workers) as pool:
        groups = pool.map(one_seed, [(s, args.switches, args.out) for s in args.seeds])
        runs = [r for group in groups for r in group]
    table = {}
    for step in CHECKPOINTS:
        table[str(step)] = {}
        for name in SCHEDULES:
            means = {}
            for arm in ARMS:
                rows = [r['scores'] for r in runs if r['step'] == step
                        and r['schedule'] == name and r['arm'] == arm]
                means[arm] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
            table[str(step)][name] = means
            print(step, name, {k: round(x, 4) for k, x in means['spectral'].items()})
    report = dict(train_seed=7012, panel_seed=7013, new_layouts=len(new_layouts()),
                  seeds=args.seeds, means=table, runs=runs)
    (args.out/'diagnostic.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
