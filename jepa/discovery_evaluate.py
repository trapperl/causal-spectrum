"""Compare discovered response groups with the brightness rule on new scenes."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .curriculum import CHECKPOINTS, TEST_PATHS, Selector
from .curriculum_diagnostic import fit_readout
from .curriculum_evaluate import inputs, margins, metrics, paired
from .discovery_train import METHODS, arguments, source_models
from .relay_transfer import digest
from .separation_evaluate import evaluate
from .separation_validation import VALID_PATHS, choose
from .world import panel

VALIDATION_SEED = 7017
TEST_SEED = 7018


def layouts():
    """Skip every placement from earlier training, validation and test panels."""
    codes = np.random.default_rng(104729).permutation(16**4)[1216:1408]
    loc = (codes[:, None] // (16 ** np.arange(4))) % 16
    return loc[:64], loc[64:]


def load_head(model, folder, run, method, step):
    path = folder / f'{method}-{step}.npz'
    with np.load(path, allow_pickle=False) as f:
        for name, param in model.params.items():
            param[:] = f[name]
    if digest(model.params) != run['checkpoints'][str(step)]:
        raise ValueError(f'Checkpoint mismatch at {path}')


def evaluate_seed(job):
    seed, switches, out = job
    folder = out / str(seed)
    report = json.loads((folder/'training.json').read_text())
    encoders, teacher = source_models(switches, out, seed)
    hashes = {m: digest(encoders[m].params) for m in METHODS}
    if seed != report['seed'] or {**hashes, 'teacher': digest(teacher.teacher)} != report['frozen']:
        raise ValueError('Incorrect frozen models')
    model = Selector(seed)
    if digest(model.params) != report['init_sha256']:
        raise ValueError('Incorrect head initialization')

    # Choose every checkpoint on familiar queries before generating test scenes.
    validation, test = layouts()
    hist, candidates = panel(validation, VALIDATION_SEED)
    targets = teacher.targets(candidates)
    gap = targets[:, 1] - targets[:, 0]
    cache = {}
    for method in METHODS:
        key = hashes[method]
        if key not in cache:
            cache[key] = encoders[method].encode(hist)[0]
        run = report['runs'][method]
        scores = {}
        for step in CHECKPOINTS:
            load_head(model, folder, run, method, step)
            values = margins(model, cache[key], VALID_PATHS, gap)
            scores[str(step)] = metrics(values, VALID_PATHS)['disagree']
        run.update(validation=scores, selected=choose(scores))

    hist, candidates = panel(test, TEST_SEED)
    targets = teacher.targets(candidates)
    # This optional supervised readout is diagnostic only. No selection or
    # training step uses it. Choice accuracy comes directly from teacher gaps.
    readout = fit_readout(teacher)
    cache.clear()
    for method in METHODS:
        key = hashes[method]
        if key not in cache:
            cache[key] = inputs(encoders[method], hist)
        run = report['runs'][method]
        run['scores'] = {}
        for step in CHECKPOINTS:
            load_head(model, folder, run, method, step)
            run['scores'][str(step)] = evaluate(model, cache[key], targets, readout, final=True)
    print('Evaluated seed', seed, flush=True)
    return report


def summarize(reports):
    table = {}
    for stage in [*map(str, CHECKPOINTS), 'selected']:
        means, hard = {}, {}
        for method in METHODS:
            runs = [r['runs'][method] for r in reports]
            rows = [r['scores'][str(r['selected']) if stage == 'selected' else stage] for r in runs]
            means[method] = {k: np.mean([r[k] for r in rows], axis=0).tolist() for k in rows[0]}
            if stage == 'selected':
                means[method]['selected_160'] = sum(r['selected'] == 160 for r in runs)
            hard[method] = [r['disagree'] for r in rows]
        differences = {m: paired(hard[m], hard['brightness']) for m in METHODS if m != 'brightness'}
        table[stage] = dict(means=means, minus_brightness=differences)
    return table


def main():
    args = arguments()
    jobs = [(s, args.switches, args.out) for s in args.seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(evaluate_seed, jobs))
    summary = summarize(reports)
    validation, test = layouts()
    result = dict(seeds=args.seeds, validation_seed=VALIDATION_SEED, test_seed=TEST_SEED,
                  validation_layouts=len(validation), test_layouts=len(test),
                  validation_paths=VALID_PATHS.tolist(), test_paths=TEST_PATHS.tolist(),
                  summary=summary, runs=reports)
    (args.out/'discovery.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    for stage, group in summary.items():
        print(stage, {m: round(v['disagree'], 3) for m, v in group['means'].items()})


if __name__ == '__main__':
    main()
