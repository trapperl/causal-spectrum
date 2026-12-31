"""Pair the signed shared-context walk with an equal-rank response SVD.

The GPU path takes BF16 discovery states and weights. A small NumPy path
exercises the same Gram construction against the independent direct SVD.
"""
from math import sqrt

import numpy as np

from .shared import RANK

CUTOFF = 1.e-4


class Unsupported(ValueError):
    """An empty mass or low response rank prevents a meaningful comparison."""

    def __init__(self, stats):
        self.stats = stats
        super().__init__("insufficient discovery support")


def _spectrum(values, rank):
    """Eigenvalues in ascending order, with only double roundoff clipped."""
    if (not np.isfinite(values).all() or values[-1] <= 0 or
            values[0] < -values[-1] * len(values) * np.finfo(np.float64).eps):
        raise FloatingPointError("invalid response Gram spectrum")
    energy = np.maximum(values, 0.)
    first = sqrt(energy[-1])
    following = sqrt(energy[-1-rank])
    tail_sq = float(energy[:-rank].sum())
    return dict(sigma_max=first, sigma_next=following, ratio=following / first,
                tail=sqrt(tail_sq), relative_tail=sqrt(tail_sq / energy.sum()),
                supported=following > CUTOFF * first)


def _float(x):
    return x.astype(np.float32, copy=False) if isinstance(x, np.ndarray) else x.float()


def _pair(x, weight, rank, check, xp):
    # Never form a 51,200-square matrix. At model scale each Gram is 2,048 square.
    w = _float(weight)
    y = w @ _float(x).T
    if not xp.isfinite(y).all():
        raise FloatingPointError("nonfinite discovery response")
    mass = xp.abs(y)
    row = mass.sum(1, dtype=xp.float64)**.5
    col = mass.sum(0, dtype=xp.float64)**.5
    del mass
    stats = dict(empty_rows=int((row == 0).sum()), empty_columns=int((col == 0).sum()))
    if stats["empty_rows"] or stats["empty_columns"]:
        raise Unsupported(stats)
    check()

    result = {}
    for name in ("walk", "svd"):
        # Use FP64 before normalization and through the eigensolve. The
        # support boundary in squared singular values is only 1e-8.
        b = y.astype(np.float64) if xp is np else y.double()
        if name == "walk":
            b /= row[:, None]
            b /= col
        contexts = b.shape[1] < b.shape[0]
        gram = b.T @ b if contexts else b @ b.T
        eigen, vectors = xp.linalg.eigh(gram)
        summary = _spectrum(eigen if xp is np else eigen.cpu().numpy(), rank)
        stats[name] = summary
        check()
        if summary["supported"]:
            # Keep matching eigenpairs in ascending order. When the smaller
            # Gram contains right vectors V, recover U = B V / sigma.
            basis = vectors[:, -rank:]
            if contexts:
                basis = b @ basis
                basis /= xp.sqrt(eigen[-rank:])
            if name == "walk":
                left = _float(basis * row[:, None])
                read = _float(basis / row[:, None])
            else:
                left = read = _float(basis)
            right = read.T @ w
            if not xp.isfinite(left).all() or not xp.isfinite(right).all():
                raise FloatingPointError("nonfinite factors")
            result[name] = left, right
            del basis, read
        del b, eigen, vectors, gram
        check()
    if len(result) != 2:
        raise Unsupported(stats)
    return result, stats


def fit_pair(x, weight, rank=RANK, check=lambda: None):
    """Return paired FP32 (left, right) factors and compact discovery metrics.

    x contains context rows and weight contains output channels. Execute the
    right factor first. A caller must also test the stored BF16 program.
    """
    if (x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1] or
            type(rank) is not int or not 0 < rank < min(*x.shape, len(weight))):
        raise ValueError("need more inputs, channels and histories than rank")
    if isinstance(x, np.ndarray) or isinstance(weight, np.ndarray):
        if not all(isinstance(a, np.ndarray) and a.dtype.kind in "fiu" for a in (x, weight)):
            raise ValueError("expected real NumPy arrays")
        with np.errstate(invalid="raise", divide="raise", over="raise"):
            return _pair(x, weight, rank, check, np)

    import torch
    if (x.device != weight.device or x.dtype != torch.bfloat16 or
            weight.dtype != torch.bfloat16 or (x.is_cuda and torch.backends.cuda.matmul.allow_tf32)):
        raise ValueError("expected colocated BF16 inputs with TF32 disabled")
    with torch.inference_mode(), torch.autocast(x.device.type, enabled=False):
        return _pair(x, weight, rank, check, torch)
