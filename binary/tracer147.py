"""Positive control for 147. Give the local drawing rule a single sketch."""

from pathlib import Path

import numpy as np

from binary import strokes146 as strokes
from binary.overlap147 import nearest


def trace(folder, banks, smoke=False):
    """Compare every output to its own source and eight unused banks.

    Axes are species, reference (own first), alignment, attempt. Consecutive
    groups of ten attempts share one source in the full run.
    """
    first, count, tries, seed = (3016, 1, 3, 147100) if smoke else (3000, 16, 10, 147300)
    scores = np.empty((len(strokes.ANIMALS), 9, 2, count*tries), dtype=np.int32)
    donor = np.zeros((2, strokes.CODES), dtype=np.int64)
    for i, (name, refs) in enumerate(zip(strokes.ANIMALS, banks, strict=True)):
        if refs.shape != (8, 32 if smoke else 128, 28, 28):
            raise ValueError("Unexpected unused bank dimensions")
        x = np.load(Path(folder)/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if x.dtype != np.uint8 or x.shape[1:] not in ((784,), (28, 28)) or len(x) < first+count:
            raise ValueError(f"Incomplete sketch file for {name}")
        order = np.random.default_rng(i).permutation(len(x))
        sources = x[order[first:first+count]].reshape(count, 28, 28) >= 100
        images = np.empty((count*tries, 28, 28), dtype=np.uint8)
        for j in range(count):
            source = sources[j:j+1]
            rng = np.random.default_rng(seed+16*i+j)
            thresholds = rng.integers(strokes.SCALE, size=(tries, 28, 28), dtype=np.int64)
            rows = slice(j*tries, (j+1)*tries)
            images[rows] = strokes.draw(source, donor, thresholds)[strokes.MODES.index("local")]
            scores[i, 0, :, rows] = nearest(images[rows], source)
        for k, bank in enumerate(refs, 1):
            scores[i, k] = nearest(images, bank[:8])
    return scores
