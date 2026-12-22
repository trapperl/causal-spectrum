"""Score separation objectives on held-out queries and fresh selector scenes."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .curriculum import CHECKPOINTS, TEST_PATHS, Selector, outcomes
from .curriculum_diagnostic import fit_readout, measure
from .curriculum_evaluate import inputs, margins, metrics, paired
from .curriculum_train import fingerprints, sources
from .evaluate import percent
from .model import ARMS
from .relay_transfer import digest
from .separation import METHODS
from .separation_train import arguments
from .world import STATES, panel

PANEL_SEED = 7014


def test_layouts():
    """Skip the original splits and all later probe and curriculum panels."""
    codes = np.random.default_rng(104729).permutation(16**4)[896:1024]
    return (codes[:, None] // (16 ** np.arange(4))) % 16


def evaluate(model, features, targets, readout, final):
    # Use one full-history prediction for both the choice and the diagnostic.
    gap = targets[:, 1] - targets[:, 0]
    prediction = model.predict_paths(features['full'], TEST_PATHS)
    pred = prediction.reshape(len(gap), len(STATES), len(TEST_PATHS), -1)
    choice = np.einsum('nlpd,npd->nlp', pred, gap[:, TEST_PATHS[:, 3]])
    signed = choice * outcomes(STATES, TEST_PATHS)
    result = metrics(signed, TEST_PATHS)
    # Check whether the average masks a loss on a specific intervention.
    a, b = TEST_PATHS[:, 1:3].T
    hard = STATES[:, a] != STATES[:, b]
    result['by_query'] = [percent(signed[:, hard[:, i], i]) for i in range(len(TEST_PATHS))]
    diagnostics = measure(prediction, targets, readout)
    # Keep the original gap-dot-product scoring convention near numerical ties.
    diagnostics.pop('choice')
    result.update(diagnostics)

    if final:
        def score(z, paths=TEST_PATHS):
            return metrics(margins(model, z, paths, gap), paths)
        masked = [score(z, TEST_PATHS[TEST_PATHS[:, 0] == s])['disagree']
                  for s, z in enumerate(features['masked'])]
        blind = score(features['blind'])
        if not np.allclose(masked + [blind['agree'], blind['disagree']], 50., atol=1e-8, rtol=0):
            raise ValueError('Masking check failed')
        dim = score(features['dim'])
        result.update(masked_disagree=float(np.mean(masked)), blind=blind['overall'],
                      dim_disagree=dim['disagree'], dim_overall=dim['overall'])
    if not all(np.all(np.isfinite(x)) for x in result.values()):
        raise FloatingPointError('Non-finite score')
    return result


def evaluate_seed(job):
    seed, switches, out = job
    folder = out / str(seed)
    log = json.loads((folder/'training.json').read_text())
    encoders = sources(switches, seed)
    if seed != log['seed'] or log['frozen'] != fingerprints(encoders):
        raise ValueError('Incorrect frozen models')
    model = Selector(seed)
    if digest(model.params) != log['init_sha256']:
        raise ValueError('Incorrect initial weights')
    teacher = encoders['baseline']
    readout = fit_readout(teacher)
    hist, candidates = panel(test_layouts(), PANEL_SEED)
    targets = teacher.targets(candidates)

    for arm in ARMS:
        features = inputs(encoders[arm], hist)
        for method in METHODS:
            run = log['runs'][method][arm]
            run['scores'] = {}
            for step in CHECKPOINTS:
                path = folder / f'{method}-{arm}-{step}.npz'
                with np.load(path, allow_pickle=False) as f:
                    for key, param in model.params.items():
                        param[:] = f[key]
                if digest(model.params) != run['checkpoints'][str(step)]:
                    raise ValueError(f'Checkpoint mismatch at {path}')
                run['scores'][str(step)] = evaluate(model, features, targets, readout, step == 320)
        print('Evaluated', seed, arm, flush=True)
    return log


def summarize(reports):
    table = {}
    for step in map(str, CHECKPOINTS):
        means, hard = {}, {}
        for method in METHODS:
            means[method], hard[method] = {}, {}
            for arm in ARMS:
                rows = [r['runs'][method][arm]['scores'][step] for r in reports]
                means[method][arm] = {k: np.mean([r[k] for r in rows], axis=0).tolist() for k in rows[0]}
                hard[method][arm] = [r['disagree'] for r in rows]
        # Every difference uses the same ordering of matched seeds.
        comparisons = {}
        for control in ('original', 'paired', 'separation', 'mean'):
            comparisons['minus_' + control] = {
                method: {arm: paired(hard[method][arm], hard[control][arm]) for arm in ARMS}
                for method in METHODS if method != control}
        spectral = {m: {a: paired(hard[m]['spectral'], hard[m][a])
                        for a in ('baseline', 'exact')} for m in METHODS}
        table[step] = dict(means=means, spectral_minus=spectral, **comparisons)
    return table


def main():
    args = arguments()
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(evaluate_seed, [(s, args.switches, args.out) for s in args.seeds]))
    summary = summarize(reports)
    result = dict(panel_seed=PANEL_SEED, seeds=args.seeds, test_layouts=len(test_layouts()),
                  test_paths=TEST_PATHS.tolist(), summary=summary, runs=reports)
    (args.out/'separation.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('Disagreement accuracy at step 320')
    for method, arms in summary['320']['means'].items():
        print(method, {a: round(s['disagree'], 3) for a, s in arms.items()})
    print('Separation minus paired MSE, percentage points')
    print(summary['320']['minus_paired']['separation'])


if __name__ == '__main__':
    main()
