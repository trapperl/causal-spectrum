"""Paired synthetic sensors. Generate all prefixes once for fair policy replays."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .active_features import measure
from .count_experiment import patterns
from .model import JEPA
from .stop_world import N, prefixes
from .train import SEEDS
from .world import split_layouts, train_batch

LEVELS = (.15, .38, .50)
B_LEVELS = (.15, .35, .45)
COUNTS = {'fit': (2, 5, 7), 'test': (3, 4, 8)}
KEY = {'fit': 75203, 'test': 75204}


def scan(teacher, rest, changes, sigma, key, limit):
    records, state = [], None
    for views, x in prefixes(teacher, rest, changes, sigma, np.random.default_rng(key)):
        measurement, state = measure(x, state)
        records.append(dict(views=views, **measurement))
        if views == limit:
            break
    return records


def clean(seed, display, split, k, level):
    """Share every A observation across hidden and null, every smooth B across direct and null."""
    key = [KEY[split], seed, display, k, level]
    rng = np.random.default_rng(key)
    b_idx = np.random.default_rng(key[:-1]+[781]).permutation(3)[level]
    sa, sb = LEVELS[level], B_LEVELS[b_idx]
    rest = train_batch(rng, split_layouts()['train'], N)[0][:, -1]
    u = rng.random(N)
    # Both views refer to the same events. One can encode an angular sector,
    # the other the continuous phase. The null has two continuous encodings.
    theta = 2*np.pi*u
    quantized = 2*np.pi*(np.floor(k*u)+.5)/k
    signals = {}
    for tag, pos in [('a', display), ('b', (display+1)%4)]:
        basis = patterns(int(rng.integers(10**6, 2**31)), pos, 4)[:2]
        for label, angle in [('smooth', theta), ('discrete', quantized)]:
            signals[tag+'_'+label] = np.column_stack((np.cos(angle), np.sin(angle))) @ basis
    return key, rest, sa, sb, signals


def triplet(teacher, seed, display, split, k, level):
    key, rest, sa, sb, signals = clean(seed, display, split, k, level)
    panels = {}
    for name, change in signals.items():
        channel = int(name.startswith('b_'))
        panels[name] = scan(teacher, rest, change, sb if channel else sa,
                            key+[channel], 4 if channel else 8)
    return dict(split=split, seed=seed, display=display, k=k, sigma_a=sa, sigma_b=sb, **panels)


def generate(job):
    root, out, seed, display, split = job
    teacher = JEPA.load(root/f'{seed}-baseline'/'step-320.npz')
    rows = [triplet(teacher, seed, display, split, k, i)
            for k in COUNTS[split] for i in range(3)]
    path = out/split/f'{seed}-{display}.json'
    path.write_text(json.dumps(rows, allow_nan=False, separators=(',', ':'))+'\n')
    print(split, seed, display, flush=True)


def read(folder, split):
    return [r for seed in SEEDS for display in range(4)
            for r in json.loads((folder/split/f'{seed}-{display}.json').read_text())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--switches', type=Path, default=Path('runs/switches'))
    parser.add_argument('--out', type=Path, default=Path('runs/active'))
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--split', choices=['both', *COUNTS], default='both')
    args = parser.parse_args()
    splits = COUNTS if args.split == 'both' else [args.split]
    for split in splits:
        (args.out/split).mkdir(parents=True, exist_ok=True)
    jobs = [(args.switches, args.out, s, d, t) for t in splits for s in SEEDS for d in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate, jobs))


if __name__ == '__main__':
    main()
