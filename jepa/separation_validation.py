"""Post-hoc check of a stopping rule with fresh validation and test scenes."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .curriculum import CHECKPOINTS, TEST_PATHS, TRAIN_PATHS, Selector
from .curriculum_evaluate import margins, metrics, paired
from .curriculum_train import fingerprints, sources
from .model import ARMS
from .relay_transfer import digest
from .separation import METHODS
from .separation_train import arguments
from .world import panel

# Validation uses the three familiar output placements per input triple.
# Select one per triple so that both panels give equal weight to each input.
VALID_PATHS = TEST_PATHS.copy()
VALID_PATHS[:, 3] = (VALID_PATHS[:, 3] + 1) % 4
if not set(map(tuple, VALID_PATHS)) <= set(map(tuple, TRAIN_PATHS)):
    raise ValueError('Validation queries must have been seen during training')


def layouts():
    codes = np.random.default_rng(104729).permutation(16**4)[1024:1216]
    loc = (codes[:, None] // (16 ** np.arange(4))) % 16
    return loc[:64], loc[64:]


def choose(validation):
    """Highest validation disagreement accuracy, breaking ties toward fewer updates."""
    return max(CHECKPOINTS, key=lambda step: (validation[str(step)], -step))


def load_head(model, folder, run, method, arm, step):
    with np.load(folder / f'{method}-{arm}-{step}.npz', allow_pickle=False) as f:
        for key, a in model.params.items():
            a[:] = f[key]
    if digest(model.params) != run['checkpoints'][str(step)]:
        raise ValueError('Head mismatch')


def one_seed(job):
    seed, switches, out = job
    folder = out / str(seed)
    log = json.loads((folder/'training.json').read_text())
    encoders = sources(switches, seed)
    if seed != log['seed'] or log['frozen'] != fingerprints(encoders):
        raise ValueError('Encoder or teacher mismatch')
    validation, test = layouts()
    teacher = encoders['baseline']
    model = Selector(seed)
    h, candidates = panel(validation, 7015)
    targets = teacher.targets(candidates)
    gap = targets[:, 1] - targets[:, 0]
    rows = []
    for arm in ARMS:
        z = encoders[arm].encode(h)[0]
        for method in METHODS:
            run = log['runs'][method][arm]
            scores = {}
            for step in CHECKPOINTS:
                load_head(model, folder, run, method, arm, step)
                m = margins(model, z, VALID_PATHS, gap)
                scores[str(step)] = metrics(m, VALID_PATHS)['disagree']
            rows.append(dict(seed=seed, arm=arm, method=method, validation=scores,
                             selected=choose(scores)))
    # Only the selected checkpoint sees the follow-up test for each run.
    h, candidates = panel(test, 7016)
    targets = teacher.targets(candidates)
    gap = targets[:, 1] - targets[:, 0]
    features = {arm: source.encode(h)[0] for arm, source in encoders.items()}
    for row in rows:
        method, arm = row['method'], row['arm']
        load_head(model, folder, log['runs'][method][arm], method, arm, row['selected'])
        row['test'] = metrics(margins(model, features[arm], TEST_PATHS, gap), TEST_PATHS)
    return rows


def main():
    args = arguments()
    with ProcessPoolExecutor(args.workers) as pool:
        groups = pool.map(one_seed, [(s, args.switches, args.out) for s in args.seeds])
        runs = [r for group in groups for r in group]
    means, hard = {}, {}
    for method in METHODS:
        means[method], hard[method] = {}, {}
        for arm in ARMS:
            rows = [r for r in runs if r['method'] == method and r['arm'] == arm]
            hard[method][arm] = [r['test']['disagree'] for r in rows]
            avg = {k: float(np.mean([r['test'][k] for r in rows])) for k in rows[0]['test']}
            avg['selected_160'] = sum(r['selected'] == 160 for r in rows)
            means[method][arm] = avg
        print(method, {a: (round(r['disagree'], 3), r['selected_160'])
                       for a, r in means[method].items()})
    differences = {a: paired(hard['separation'][a], hard['paired'][a]) for a in ARMS}
    report = dict(validation_seed=7015, test_seed=7016, validation_layouts=64, test_layouts=128,
                  validation_paths=VALID_PATHS.tolist(), seeds=args.seeds, means=means,
                  separation_minus_paired=differences, runs=runs)
    (args.out/'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
