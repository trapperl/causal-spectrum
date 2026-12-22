"""Independent motion panels for the association task, with scoring keys separate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .assoc_world import arrays, capture, describe, layouts, paired_gallery, render
from .count_groups import discover
from .model import JEPA
from .stop_policy import evidence
from .stop_world import N
from .train import SEEDS
from .world import train_batch


def move(x, turns, row, col):
    """Turn each 8x8 tile counterclockwise, then shift by whole tiles on a torus."""
    if turns not in range(4) or row not in (0, 1) or col not in (0, 1):
        raise ValueError('Expected 0..3 quarter turns and binary row and col')
    x = np.asarray(x)
    if not x.ndim or x.shape[-1] != 256:
        raise ValueError('Expected a final dimension of 256 pixels')
    tiles = np.rot90(x.reshape(*x.shape[:-1], 2, 8, 2, 8), turns, axes=(-3, -1))
    image = tiles.reshape(*x.shape[:-1], 16, 16)
    return np.roll(image, (8 * row, 8 * col), axis=(-2, -1)).reshape(x.shape)


def query(teacher, plane, k, rng):
    """Use the same new panel for two independently estimated count gates."""
    rest = train_batch(rng, layouts(), N)[0][:, -1]
    angle = 2 * np.pi * ((np.floor(k * rng.random(N)) + .5) / k)
    hidden, pixels = capture(teacher, rest, render(plane, angle), .10, rng)
    model = discover(pixels)
    return (describe(hidden, pixels, True), model.count, evidence(model, pixels)['strength'])


def generate(job):
    root, out, seed = job
    rng = np.random.default_rng([94723, seed])
    teacher = JEPA.load(root / f'{seed}-baseline' / 'step-320.npz')
    gallery, targets, _ = paired_gallery(teacher, 'mixed', rng)
    queries = []
    for token, plane, _, k in targets:
        turns = int(rng.integers(1, 4))
        row, col = divmod(int(rng.integers(1, 4)), 2)
        wrong = 4 if k != 4 else 6
        for tag, n, t, r, c in (
            ('turn', k, turns, 0, 0),
            ('move', k, 0, row, col),
            ('both', k, turns, row, col),
            ('same', k, 0, 0, 0),
            ('conflict', wrong, turns, row, col),
        ):
            panel = query(teacher, move(plane, t, r, c), n, rng)
            queries.append((panel, tag, token, n, t, r, c))
    rng.shuffle(gallery)
    rng.shuffle(queries)
    np.savez(out / f'{seed}-store.npz', tokens=[t for t, _ in gallery],
             **arrays([b for _, b in gallery]))
    panels, pixel_counts, pixel_strengths = zip(*(q[0] for q in queries))
    np.savez(out / f'{seed}-queries.npz', **arrays(panels, True),
             pixel_count=pixel_counts, pixel_strength=pixel_strengths)
    names = ('kind', 'target', 'count', 'turns', 'row', 'col')
    np.savez(out / f'{seed}-truth.npz', **dict(zip(names, zip(*(q[1:] for q in queries)))))
    print('Spatial panels', seed, len(queries), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--switches', type=Path, default=Path('runs/switches'))
    p.add_argument('--out', type=Path, default=Path('runs/motion'))
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    folder = args.out / 'spatial'
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate, [(args.switches, folder, s) for s in SEEDS]))
