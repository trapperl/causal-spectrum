"""Reproduce the 146 local eight-sketch baseline and reserve the 148 controls.

The digest covers every method in the original order. Only local drawings
are scored here. All arrays, including the random thresholds, stay in memory.
"""

from hashlib import sha256
from pathlib import Path
import platform

import numpy as np

from binary import judge146, replay147, strokes146 as strokes


def replay(folder, smoke=False):
    """Return eight training sketches, local baselines, thresholds and a JSON audit."""
    names = strokes.ANIMALS
    n, seed = (6, 146100) if smoke else (80, 146200)
    check = replay147._check
    if not smoke:
        reference = replay147._reference()["8"]
        check(reference["attempts_per_method"], 800, "attempt count")
        check(reference["right"]["local"], 404, "original local score")
        check(sorted(reference["each"]), sorted(names), "species")

    data, _, _, donors = strokes.load_split(folder, smoke)
    check(donors, 32 if smoke else 1024, "donor count")
    check(len(data), len(names), "animal count")
    train = np.asarray([x[:8] for x in data], dtype=np.uint8)
    pools = [strokes._counts(strokes.contexts(x[:donors]), x[:donors], strokes.CODES)
             for x in data]
    total = np.sum(pools, axis=0)
    uniforms = np.empty((len(names), n, 28, 28), dtype=np.int64)
    baselines = np.empty(uniforms.shape, dtype=np.uint8)
    digest = sha256()
    for i, pool in enumerate(pools):
        rng = np.random.default_rng(seed+i)
        uniforms[i] = rng.integers(strokes.SCALE, size=(n, 28, 28), dtype=np.int64)
        batch = strokes.draw(train[i], total-pool, uniforms[i])
        digest.update(batch.tobytes(order="C"))
        baselines[i] = batch[strokes.MODES.index("local")]
    if not smoke:
        check(digest.hexdigest(), reference["digest"], "8 digest")

    judge = judge146.make_judge(folder, smoke)
    by_animal = {}
    for i, name in enumerate(names):
        by_animal[name] = int((judge.predict(baselines[i]) == i).sum())
        if not smoke:
            check(by_animal[name], reference["each"][name]["right"]["local"], f"{name} local")
    right = sum(by_animal.values())
    if not smoke:
        check(right, reference["right"]["local"], "local total")
    verification = dict(digest=digest.hexdigest(), source_revision=replay147.SOURCE_REVISION,
                        checked=not smoke, smoke=smoke, seed_base=seed,
                        python=platform.python_version(), numpy=np.__version__,
                        by_animal=by_animal, right=right, total=len(names)*n)
    return train, baselines, uniforms, verification


def swaps(folder, smoke=False):
    """Fresh rows immediately after 147's last unused donor, by species."""
    first, middle, stop = (1374, 1376, 1384) if smoke else (77880, 77884, 77892)
    rows = []
    for i, name in enumerate(strokes.ANIMALS):
        x = np.load(Path(folder)/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if x.dtype != np.uint8 or x.shape[1:] not in ((784,), (28, 28)) or len(x) < stop:
            raise ValueError(f"Incomplete sketch file for {name}")
        order = np.random.default_rng(i).permutation(len(x))
        rows.append(x[order[first:stop]].reshape(-1, 28, 28) >= 100)
    data = np.asarray(rows, dtype=np.uint8)
    return data[:, :middle-first].copy(), data[:, middle-first:].copy()
