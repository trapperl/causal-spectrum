"""Per-tensor empirical BF16 coding costs. Only summaries are public.

These are zero-order data costs at ideal fractional bit lengths. They omit
tables, padding and overhead. They do not bound general lossless compression,
which can exploit dependencies between weights or across tensors.
"""
from math import fsum

import numpy as np

WORDS = 1 << 16
CHUNK = 1 << 17
_FIELDS = ("joint", "sign", "exponent", "fraction")


def histogram(batch):
    """Count the raw BF16 bit patterns, including both signs of zero."""
    if (not isinstance(batch, np.ndarray) or batch.dtype != np.uint16
            or batch.ndim not in (1, 2) or not batch.flags.c_contiguous):
        raise ValueError("expected contiguous native uint16 words")
    words = batch.reshape(-1)
    counts = np.zeros(WORDS, dtype=np.int64)
    # Bound bincount's implicit native-integer conversion to one chunk.
    for start in range(0, words.size, CHUNK):
        counts += np.bincount(words[start:start+CHUNK], minlength=WORDS)
    return counts


def _summary(tensors, n, joint, sign, exponent, fraction):
    separate = fsum((sign, exponent, fraction))
    return dict(tensors=tensors, parameters=n, raw_bytes=2*n,
                joint_bits_per_weight=joint, sign_bits_per_weight=sign,
                exponent_bits_per_weight=exponent, fraction_bits_per_weight=fraction,
                separate_bits_per_weight=separate,
                joint_ideal_bytes=n*joint/8, separate_ideal_bytes=n*separate/8)


def summarize(counts):
    """Sum batch histograms for a single tensor before taking entropies."""
    if (not isinstance(counts, np.ndarray) or counts.shape != (WORDS,)
            or counts.dtype.kind not in "iu" or (counts < 0).any()):
        raise ValueError("expected nonnegative BF16 word counts")
    # Check the total before integer reductions over the three bit fields.
    n = sum(map(int, counts))
    if not 0 < n <= np.iinfo(np.int64).max:
        raise ValueError("invalid BF16 symbol count")

    def bits(h):
        p = h[h > 0].astype(np.float64) / n
        return float(np.sum(-p * np.log2(p)))

    # Sign bit 15, exponent bits 14..7, explicit fraction bits 6..0.
    table = counts.reshape(2, 256, 128)
    return _summary(1, n, bits(counts), bits(table.sum(axis=(1, 2))),
                    bits(table.sum(axis=(0, 2))), bits(table.sum(axis=(0, 1))))


def combine(summaries):
    """Weight per-tensor rates by parameter count, preserving separate models."""
    rows = tuple(summaries)
    if not rows or any(r["parameters"] <= 0 or r["tensors"] <= 0 for r in rows):
        raise ValueError("expected nonempty tensor summaries")
    n = sum(r["parameters"] for r in rows)
    rates = [fsum(r["parameters"] * r[k+"_bits_per_weight"] for r in rows)/n
             for k in _FIELDS]
    return _summary(sum(r["tensors"] for r in rows), n, *rates)
