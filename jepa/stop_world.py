"""Fresh matched observations for stopping experiments."""
import argparse
from pathlib import Path

import numpy as np

from .count_experiment import patterns
from .discovery import hidden
from .stop_policy import STAGES
from .train import SEEDS
from .world import split_layouts, train_batch

N = 512
LEVELS = (.1, .25, .5)


def test_layouts():
    codes = np.random.default_rng(104729).permutation(16**4)[1536:1664]
    return (codes[:, None] // (16 ** np.arange(4))) % 16


def scene(seed, display, kind, count, phase):
    # Independent RNG streams for episodes, observations and labels. Within
    # each episode, noise levels use the same events and standardized draws.
    kind_id = ('regular', 'uneven', 'continuous').index(kind)
    key = [seed, display, kind_id, count or 0, phase]
    rng = np.random.default_rng(key)
    visual_seed = int(rng.integers(10**6, 2**31))
    basis = patterns(visual_seed, display, 4)[:2]
    u = rng.random(2*N)
    if kind == 'continuous':
        labels = None
        theta = 2*np.pi*u
    else:
        spacing = rng.uniform(.7, 1.3, count) if kind == 'uneven' else np.ones(count)
        weights = np.linspace(1., 4., count) if kind == 'uneven' else np.ones(count)
        labels = np.searchsorted(np.cumsum(weights)/weights.sum(), u)
        angles = 2*np.pi*np.r_[0., np.cumsum(spacing)[:-1]]/spacing.sum()
        theta = angles[labels]
    changes = np.column_stack((np.cos(theta), np.sin(theta))) @ basis
    train = train_batch(rng, split_layouts()['train'], N)[0][:, -1]
    test = train_batch(rng, test_layouts(), N)[0][:, -1]
    return np.vstack((train, test)), changes, labels, key


def prefixes(teacher, rest, changes, sigma, rng):
    base = hidden(teacher, rest)
    total = np.zeros_like(base, dtype=np.float64)
    for frame in range(1, STAGES[-1]+1):
        noise = rng.standard_normal(changes.shape)
        total += hidden(teacher, rest+(changes+sigma*noise).astype(np.float32)) - base
        if frame in STAGES:
            yield frame, total / frame


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('runs/stopping'))
    p.add_argument('--switches', type=Path, default=Path('runs/switches'))
    p.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    if args.workers < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error('Use positive workers and unique nonnegative seeds')
    return args
