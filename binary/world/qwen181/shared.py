"""Small real-arithmetic reference for signed shared-context factors.

This uses a direct FP64 SVD for test fixtures. It is deliberately independent
of the streaming decoder, its BF16 arithmetic and any run authorization.
"""
from math import prod

import numpy as np

from ..qwen177.source import CONFIG, LAYER, SHAPES
from ..qwen177.structure import Q, K, V, O, GATE, UP, DOWN

GROUPS = ((Q, K, V), (O,), (GATE, UP), (DOWN,))
RANK = 992
LIMIT = 17 << 30


def payload(rank=RANK):
    """BF16 tensor bytes. Pool only maps with the same input at the same layer."""
    if type(rank) is not int or rank <= 0:
        raise ValueError("positive integer rank required")
    layers = CONFIG["num_hidden_layers"]
    fixed = 2 * sum(prod(shape) for shape in SHAPES.values())
    factors = 0
    for group in GROUPS:
        width, = {LAYER[key][1] for key in group}
        height = sum(LAYER[key][0] for key in group)
        if rank > min(width, height):
            raise ValueError("rank exceeds map dimension")
        fixed -= 2 * layers * height * width
        factors += 2 * layers * rank * (width + height)
    return fixed, factors


def response_table(x, weight, *, shared):
    """Rows are output channels. Columns are observed input contexts.

    For the signed walk the row and column masses are L1 norms. Returning
    their square roots also gives the inverse transforms for the factors.
    """
    x, weight = (np.asarray(z, dtype=np.float64) for z in (x, weight))
    if (x.ndim != 2 or weight.ndim != 2 or not x.size or not weight.size
            or x.shape[1] != weight.shape[1] or type(shared) is not bool):
        raise ValueError("expected input rows and compatible map rows")
    if not (np.isfinite(x).all() and np.isfinite(weight).all()):
        raise ValueError("nonfinite input")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        y = weight @ x.T
        row = np.sqrt(np.abs(y).sum(axis=1))
        col = np.sqrt(np.abs(y).sum(axis=0))
        if not row.all() or not col.all():
            raise ValueError("empty support cannot justify a substitution")
        if not shared:
            row.fill(1.)
            col.fill(1.)
        return y / row[:, None] / col, row, col


def factors(x, weight, rank, *, shared=True):
    """Return L, R and the optimal local residual norm on the given table.

    A jointly fitted map is L @ R. Inference must apply R and then L.
    The norm uses the chosen metric and is never a forecast acceptance test.
    """
    table, row, _ = response_table(x, weight, shared=shared)
    if type(rank) is not int or not 0 < rank <= min(*table.shape, np.shape(weight)[1]):
        raise ValueError("invalid factor rank")
    u, s, _ = np.linalg.svd(table, full_matrices=False)
    if s[rank-1] <= s[0] * max(table.shape) * np.finfo(s.dtype).eps:
        raise ValueError("insufficient observed rank")
    basis = u[:, :rank]
    left = row[:, None] * basis
    right = basis.T @ (np.asarray(weight, dtype=np.float64) / row[:, None])
    return left, right, float(np.linalg.norm(s[rank:]))
