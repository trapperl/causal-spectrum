"""Post-fit diagnostics. No function here proposes or changes a correction."""
import numpy as np

from ..qwen177.search import _array
from ..qwen177.structure import take
from ..qwen178.fold import RIDGE, ANCHORS, projector, representatives
from .fit import _signal
from .span import Span


def _relative(pred, target):
    scale = float(np.linalg.norm(target.astype(np.float64, copy=False)))
    error = float(np.linalg.norm(pred - target))
    if not np.isfinite(scale + error):
        raise FloatingPointError("nonfinite confirmation error")
    # A zero signal has no relative scale. Report the absolute error instead
    # and count these rows separately.
    return error / scale if scale else error


class Transfer:
    """Apply discovery-only ridge coefficients on different rows.

    With normalized discovery columns A and equally scaled confirmation
    columns C, the predicted read is C A.T (A A.T + ridge I)^-1 T.
    Accumulate the two small kernels as the cuts shrink. This avoids
    constructing a second output matrix with 25,599 columns.
    """

    def __init__(self, x, y, order):
        self.x, self.y, self.order = x, y, order
        self.kernel = RIDGE * np.eye(len(x))
        self.cross = np.zeros((len(y), len(x)))
        self.end = len(order)

    def all_survivors(self, cut, target):
        if not 0 <= cut <= self.end:
            raise ValueError("expected descending cuts")
        ids = self.order[cut:self.end]
        a = self.x[:, ids].astype(np.float64)
        lengths = np.linalg.norm(a, axis=0)
        # A silent discovery column gets coefficient zero, including on C.
        divisor = np.where(lengths > 0, lengths, 1.)
        a /= divisor
        c = self.y[:, ids] / divisor
        self.kernel += a @ a.T
        self.cross += c @ a.T
        self.end = cut
        return self.cross @ np.linalg.solve(self.kernel, target)

    def selected(self, ids, target):
        if not len(ids):
            return np.zeros((len(self.y), target.shape[1]))
        if len(ids) > len(self.x):
            # The same dual form also bounds diagnostics in the rare case
            # that more than 64 distinct exact groups are retained.
            return Transfer(self.x, self.y, ids).all_survivors(0, target)
        return self.y[:, ids] @ (projector(self.x, ids, RIDGE) @ target)


def validate(x, y, weight, energy, order, bank):
    """Report free spans on confirmation and true transfer without refitting."""
    largest = max(bank)
    pinned = representatives(x, order[:largest], order[largest:], energy, ANCHORS)
    span = Span(y, order, pinned)
    model = Transfer(x, y, order)
    out = {}
    for k in sorted(bank, reverse=True):
        ids, read = bank[k]
        target = _signal(x, weight, order[:k])
        actual = _signal(y, weight, order[:k])
        row = {"confirm_" + key: v for key, v in span.measure(k, ids, actual).items()}
        row.update(transfer_pinned=_relative(model.selected(pinned, target), actual),
                   transfer_current=_relative(model.selected(ids, target), actual),
                   transfer_all=_relative(model.all_survivors(k, target), actual),
                   zero_confirm_target=int(not np.any(actual)))
        # Evaluate the actual edited read as stored, including conversion to
        # BF16 on Torch. Only the matrix multiplication here is in FP64.
        if not isinstance(weight, np.ndarray):
            import torch
            read = _array(torch.as_tensor(read, dtype=weight.dtype, device=weight.device))
        delta = read.astype(np.float64) - _array(take(weight, 1, ids))
        row["stored_transfer"] = _relative(y[:, ids] @ delta.T, actual)
        out[str(k)] = row
    return out
