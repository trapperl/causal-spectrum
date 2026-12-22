"""Generate noisy multi-outcome scenes, fit blind estimators and score on new data."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .count_groups import discover
from .count_metrics import score
from .discovery import hidden, unit
from .model import JEPA
from .train import SEEDS
from .world import split_layouts, train_batch

COUNTS = (3, 4, 8, 1, 5)
LEVELS = (0., .01, .1, .25, .5)
N_TRAIN, N_TEST = 512, 2048


def patterns(seed, display, count):
    """Every alphabet uses the same two randomly chosen visual directions."""
    rng = np.random.default_rng([seed, display, 7201])
    matrix = rng.normal(size=(16, 2))
    basis, _ = np.linalg.qr(matrix - matrix.mean(0))
    theta = rng.uniform(0., 2*np.pi) + 2*np.pi*np.arange(count) / count
    patch = 2 * (np.column_stack((np.cos(theta), np.sin(theta))) @ basis.T)
    frames = np.zeros((count, 16, 16))
    r, c = 2 + 8*(display//2), 2 + 8*(display % 2)
    frames[:, r:r+4, c:c+4] = patch.reshape(count, 4, 4)
    return frames.reshape(count, 256)


def test_layouts():
    codes = np.random.default_rng(104729).permutation(16**4)[1408:1536]
    return (codes[:, None] // (16 ** np.arange(4))) % 16


def observations(seed, display, count):
    templates = patterns(seed, display, count)
    rng = np.random.default_rng([seed, display, 7202])
    # The sample count and ordering contain no balanced-block signal.
    uniform = rng.random(N_TRAIN + N_TEST)
    labels = (uniform * count).astype(int)
    noise = rng.standard_normal((N_TRAIN + N_TEST, 256))
    a = train_batch(rng, split_layouts()['train'], N_TRAIN)[0][:, -1]
    b = train_batch(rng, test_layouts(), N_TEST)[0][:, -1]
    return np.vstack([a, b]), templates[labels], noise, labels


def connected_count(x):
    """Count positive-cosine components by traversal, without diagonalizing again."""
    normed = unit(x)
    graph = normed @ normed.T >= 1.e-8
    unseen = np.ones(len(x), dtype=bool)
    count = 0
    while unseen.any():
        count += 1
        frontier = np.array([unseen.argmax()])
        while len(frontier):
            unseen[frontier] = False
            frontier = np.flatnonzero(unseen & graph[frontier].any(axis=0))
    return count


def one_display(job):
    switches, out, seed, display = job
    teacher = JEPA.load(switches / f'{seed}-baseline' / 'step-320.npz')
    rows, weights = [], {}
    for count in COUNTS:
        rest, clean, noise, truth = observations(seed, display, count)
        reference = hidden(teacher, rest)
        for index, sigma in enumerate(LEVELS):
            raw = clean + sigma * noise
            neural = hidden(teacher, rest + raw.astype(np.float32)) - reference
            for space, x in [('pixels', raw), ('hidden', neural)]:
                train, test = x[:N_TRAIN], x[N_TRAIN:]
                model = discover(train)
                a, b = model.predict(train), model.predict(test)
                result = score(truth[:N_TRAIN], truth[N_TRAIN:], a, b)
                legacy = connected_count(train)
                prefix = f'{count}_{index}_{space}'
                for key in ('mean', 'basis', 'centers', 'eigenvalues'):
                    weights[prefix+'_'+key] = getattr(model, key)
                rows.append(dict(seed=seed, display=display, outcomes=count, noise=sigma,
                                 space=space, predicted=model.count, rank=model.basis.shape[1],
                                 ratio=model.ratio, width=model.width, connected=legacy,
                                 **result))
    np.savez(out / f'{seed}-{display}.npz', **weights)
    print('Scored seed', seed, 'display', display, flush=True)
    return rows


def summarize(rows):
    report = []
    for space in ('hidden', 'pixels'):
        for count in COUNTS:
            for noise in LEVELS:
                trials = [r for r in rows if (r['space'], r['outcomes'], r['noise'])
                          == (space, count, noise)]
                report.append(dict(space=space, outcomes=count, noise=noise,
                                   trials=len(trials), hits=sum(r['predicted']==count for r in trials),
                                   guesses=dict(sorted(Counter(r['predicted'] for r in trials).items())),
                                   ranks=dict(sorted(Counter(r['rank'] for r in trials).items())),
                                   connected_hits=sum(r['connected']==count for r in trials),
                                   accuracy=float(np.mean([r['accuracy'] for r in trials])),
                                   ari=float(np.mean([r['ari'] for r in trials]))))
    return report


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--out', type=Path, default=Path('runs/counts'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    if args.workers < 1 or min(args.seeds)<0 or len(set(args.seeds))!=len(args.seeds):
        parser.error('Use positive workers and unique nonnegative seeds')
    return args


def main():
    args = arguments()
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [(args.switches, args.out, s, d) for s in args.seeds for d in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        runs = [r for group in pool.map(one_display, jobs) for r in group]
    summary = summarize(runs)
    report = dict(seeds=args.seeds, levels=LEVELS, train=N_TRAIN, test=N_TEST,
                  numpy=np.__version__, summary=summary, runs=runs)
    (args.out/'counts.json').write_text(json.dumps(report, allow_nan=False, indent=2)+'\n')
    for s in summary:
        print(s['space'], s['outcomes'], s['noise'], s['hits'], round(s['ari'], 3))


if __name__ == '__main__':
    main()
