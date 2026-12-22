"""Evaluate both selector checkpoints and compute matched seed differences."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from .curriculum import CHECKPOINTS, SCHEDULES, TEST_PATHS, Selector, outcomes, test_layouts
from .curriculum_train import arguments, fingerprints, sources
from .evaluate import percent
from .model import ARMS
from .relay_transfer import digest
from .world import STATES, panel

PANEL_SEED = 7011


def margins(model, z, paths, gap):
    predictions = model.predict_paths(z, paths).reshape(len(gap), len(STATES), len(paths), -1)
    choice = np.einsum('nlpd,npd->nlp', predictions, gap[:, paths[:, 3]])
    return choice * outcomes(STATES, paths)


def metrics(values, paths):
    s, a, b, _ = paths.T
    easy = STATES[:, a] == STATES[:, b]
    # Compare two histories differing only in the selector. Count a success
    # only when the prediction is correct on both members of a hard pair.
    row, col = np.nonzero((~easy) & (STATES[:, s] > 0))
    flipped = row ^ (1 << (3 - s[col]))
    both = (values[:, row, col] > 1e-7) & (values[:, flipped, col] > 1e-7)
    return dict(overall=percent(values), agree=percent(values[:, easy]),
                disagree=percent(values[:, ~easy]), both_correct=float(100 * both.mean()))


def inputs(encoder, hist):
    neutral = np.repeat(hist[:, -1:], 4, axis=1)
    masked = []
    for s in range(4):
        x = hist.copy()
        quadrant = x.reshape(-1, 4, 2, 8, 2, 8)[:, :, s//2, :, s%2, :]
        quadrant[:, :3] = quadrant[:, 3:]
        masked.append(encoder.encode(x)[0])
    return dict(full=encoder.encode(hist)[0], masked=masked, blind=encoder.encode(neutral)[0],
                dim=encoder.encode(neutral + 0.25 * (hist - neutral))[0])


def evaluate(model, features, gap, final):
    def score(z, paths=TEST_PATHS):
        return metrics(margins(model, z, paths, gap), paths)
    result = score(features['full'])
    if final:
        masked = [score(z, TEST_PATHS[TEST_PATHS[:, 0] == i])['disagree']
                  for i, z in enumerate(features['masked'])]
        blind = score(features['blind'])
        if not np.allclose(masked + [blind['disagree'], blind['agree']], 50., atol=1e-8, rtol=0):
            raise ValueError('Masking check failed')
        dim = score(features['dim'])
        result.update(masked_disagree=float(np.mean(masked)), blind=blind['overall'],
                      dim_disagree=dim['disagree'], dim_overall=dim['overall'])
    if not all(np.isfinite(x) for x in result.values()):
        raise FloatingPointError('Evaluation is non-finite')
    return result


def evaluate_seed(job):
    seed, switches, out = job
    directory = out / str(seed)
    report = json.loads((directory / 'training.json').read_text())
    encoders = sources(switches, seed)
    if seed != report['seed'] or fingerprints(encoders) != report['frozen']:
        raise ValueError('Encoder or teacher mismatch')
    hist, candidates = panel(test_layouts(), PANEL_SEED)
    target = encoders['baseline'].targets(candidates)
    gap = target[:, 1] - target[:, 0]
    model = Selector(seed)
    if digest(model.params) != report['init_sha256']:
        raise ValueError('Incorrect initialization')
    for arm in ARMS:
        features = inputs(encoders[arm], hist)
        for name in SCHEDULES:
            run = report['schedules'][name]['runs'][arm]
            run['scores'] = {}
            for step in CHECKPOINTS:
                with np.load(directory / f'{name}-{arm}-{step}.npz', allow_pickle=False) as f:
                    for key, a in model.params.items():
                        a[:] = f[key]
                if digest(model.params) != run['checkpoints'][str(step)]:
                    raise ValueError('Checkpoint mismatch')
                run['scores'][str(step)] = evaluate(model, features, gap, step == 320)
        print('Evaluated', seed, arm, flush=True)
    return report


def paired(a, b):
    delta = np.asarray(a) - np.asarray(b)
    return dict(points=delta.tolist(), mean=float(delta.mean()),
                sd=float(delta.std(ddof=1)) if len(delta) > 1 else None)


def summarize(reports):
    table = {}
    for step in map(str, CHECKPOINTS):
        scores, data = {}, {}
        for name in SCHEDULES:
            scores[name], data[name] = {}, {}
            for arm in ARMS:
                rows = [r['schedules'][name]['runs'][arm]['scores'][step] for r in reports]
                scores[name][arm] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                data[name][arm] = [r['disagree'] for r in rows]
        comparisons = {}
        for arm in ARMS:
            comparisons[arm] = {name: paired(data['easy_first'][arm], data[name][arm])
                                for name in SCHEDULES if name != 'easy_first'}
        group = {name: {arm: paired(data[name]['spectral'], data[name][arm])
                        for arm in ('baseline', 'exact')} for name in SCHEDULES}
        table[step] = dict(means=scores, easy_first_minus=comparisons, spectral_minus=group)
    return table


def main():
    args = arguments()
    with ProcessPoolExecutor(args.workers) as pool:
        reports = list(pool.map(evaluate_seed, [(s, args.switches, args.out) for s in args.seeds]))
    table = summarize(reports)
    result = dict(panel_seed=PANEL_SEED, seeds=args.seeds, test_layouts=len(test_layouts()),
                  test_paths=TEST_PATHS.tolist(), summary=table, runs=reports)
    (args.out/'curriculum.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('Easy first minus shuffled, disagreement accuracy, spectral at step 320')
    print(table['320']['easy_first_minus']['spectral']['shuffled'])


if __name__ == '__main__':
    main()
