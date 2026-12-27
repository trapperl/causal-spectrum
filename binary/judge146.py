"""Balanced held-out sketch judge for experiment 146. NumPy 2, CPU only.

The judge never sees a generator's training data, requested class or scores.
The reference samples come from a separate slice of each class permutation.
"""

from pathlib import Path

import numpy as np

from binary.strokes146 import ANIMALS


K = 15
BATCH = 24


def _pack(images):
    x = np.asarray(images)
    if (x.ndim != 3 or x.shape[1:] != (28, 28) or x.dtype.kind not in "biu"
            or np.any((x < 0) | (x > 1))):
        raise ValueError("Expected binary images of shape (n, 28, 28)")
    # 784 bits fit into 13 uint64 words. Padding contributes no ink.
    bits = np.packbits(x.reshape(len(x), 784), axis=1)
    packed = np.pad(bits, ((0, 0), (0, 6))).view(np.uint64)
    return packed, np.bitwise_count(packed).sum(axis=1, dtype=np.int32)


class InkJudge:
    """Unweighted 15-neighbor vote by shared ink divided by union ink.

    Split the remaining votes equally among all neighbors tied at the
    cutoff. Reject ties for first place and zero-overlap queries as -1,
    including blank drawings. Neither input order nor label order breaks ties.
    """

    def __init__(self, images, labels):
        self.bits, self.ink = _pack(images)
        y = np.asarray(labels)
        if (len(self.ink) < K or y.shape != (len(self.ink),) or y.dtype.kind not in "iu"
                or np.any((y < 0) | (y >= len(ANIMALS)))):
            raise ValueError("Need at least 15 references with valid animal labels")
        self.votes = np.eye(len(ANIMALS), dtype=np.int32)[y]

    def predict(self, images):
        bits, ink = _pack(images)
        answer = np.full(len(ink), -1, dtype=np.int64)
        for start in range(0, len(bits), BATCH):
            rows = slice(start, start+BATCH)
            both = np.bitwise_count(bits[rows, None, :] & self.bits).sum(axis=2, dtype=np.int32)
            union = ink[rows, None] + self.ink - both
            # Distinct Jaccard fractions differ by at least 1/784² > 2^-20.
            # This integer key preserves every order and tie, with 0/0 set to 0.
            score = (both << 20) // np.maximum(union, 1)
            cut = np.partition(score, -K, axis=1)[:, -K, None]
            above, equal = score > cut, score == cut
            left = K - above.sum(axis=1, keepdims=True)
            tied = equal.sum(axis=1, keepdims=True)
            # Multiply all votes by the common denominator to keep ties exact.
            votes = (above @ self.votes)*tied + (equal @ self.votes)*left
            winners = votes == votes.max(axis=1, keepdims=True)
            unique = (winners.sum(axis=1) == 1) & (score.max(axis=1) > 0)
            answer[rows] = np.where(unique, votes.argmax(axis=1), -1)
        return answer


def make_judge(folder, smoke=False):
    """Reserve 4,096 unseen references per animal, or 32 in the smoke run."""
    first, stop = (1040, 1072) if smoke else (71656, 75752)
    samples = []
    for i, name in enumerate(ANIMALS):
        x = np.load(Path(folder)/f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if x.dtype != np.uint8 or x.shape[1:] not in ((784,), (28, 28)) or len(x) < stop:
            raise ValueError(f"Need complete Quick, Draw! data for {name}")
        order = np.random.default_rng(i).permutation(len(x))
        samples.append(x[order[first:stop]].reshape(-1, 28, 28) >= 100)
    labels = np.repeat(np.arange(len(ANIMALS)), stop-first)
    return InkJudge(np.concatenate(samples), labels)
