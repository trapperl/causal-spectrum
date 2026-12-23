"""Prefix search for the overnight binary experiment, with optional CUDA.

Each evidence block has eight fitting bits followed by four validation bits.
Only the fit bits reach either backend. Signed unit dot products have integer
partial sums in [-64, 64], exactly representable in float32.
"""
from operator import index

import numpy as np


STAGES, BLOCK, FIT = 8, 12, 8
COLUMNS = np.arange(STAGES)[:, None] * BLOCK + np.arange(FIT)


def _fit_bits(values):
    a = np.asarray(values)
    if a.ndim != 2 or not len(a) or a.shape[1] < STAGES * BLOCK:
        raise ValueError('Expected a nonempty matrix with at least 96 columns')
    # Shape [stage, row, bit]. Validation, feedback and audit columns never
    # enter the dot products or input checks.
    selected = np.ascontiguousarray(a[:, COLUMNS].transpose(1, 0, 2))
    if selected.dtype.kind not in 'iub' or selected.min() < 0 or selected.max() > 1:
        raise ValueError('Expected binary fitting observations')
    return selected


def _signed(bits):
    return bits.astype(np.float32) * 2 - 1


def _cpu(candidates, labels, batch):
    x, y = _signed(candidates), _signed(labels)
    n = y.shape[1]
    result = np.empty((n, STAGES, 3), dtype=np.int32)
    for lo in range(0, n, batch):
        sl = slice(lo, lo + batch)
        scores = y[0, sl] @ x[0].T
        for step in range(STAGES):
            if step:
                scores += y[step, sl] @ x[step].T
            ids = scores.argmax(axis=1)
            top = scores[np.arange(len(ids)), ids]
            result[sl, step, 0] = ids
            result[sl, step, 1] = ((step+1)*FIT - top) / 2
            result[sl, step, 2] = (scores == top[:, None]).sum(axis=1, dtype=np.int32)
        del scores
    return result


def _cuda(candidates, labels, batch, torch):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    x = torch.from_numpy(_signed(candidates)).to('cuda')
    y = torch.from_numpy(_signed(labels)).to('cuda')
    n = y.shape[1]
    result = torch.empty((n, STAGES, 3), dtype=torch.int32, device='cuda')
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for lo in range(0, n, batch):
            sl = slice(lo, lo + batch)
            scores = torch.mm(y[0, sl], x[0].T)
            for step in range(STAGES):
                if step:
                    scores.addmm_(y[step, sl], x[step].T)
                # max(dim) and NumPy argmax both pick the first tied row.
                top, ids = scores.max(dim=1)
                result[sl, step, 0] = ids
                result[sl, step, 1] = ((step+1)*FIT - top) / 2
                result[sl, step, 2] = (scores == top[:, None]).sum(dim=1, dtype=torch.int32)
            del scores
        return result.cpu().numpy()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32


def _check(candidates, labels, result):
    """Count literal bit mismatches on the first episode at every prefix."""
    errors = np.zeros(candidates.shape[1], dtype=np.int32)
    for step, bits in enumerate(candidates):
        errors += np.count_nonzero(bits != labels[step, 0], axis=1).astype(np.int32)
        first = errors.argmin()
        expected = (first, errors[first], np.count_nonzero(errors == errors[first]))
        if tuple(result[0, step]) != expected:
            raise AssertionError(f'Integer Hamming check failed at step {step+1}')


def search(table, observed, torch=None, batch=256, verify=False):
    """Return (first winner IDs, misses, tie counts) as [episodes, 8] int32 arrays.

    Each stage adds eight fitting observations. The tie count includes the
    winner. Pass the torch module to use CUDA. In CUDA smoke mode verify=True
    compares every output with a separate NumPy pass.
    """
    batch = index(batch)
    if batch < 1:
        raise ValueError('Batch size must be positive')
    candidates, labels = _fit_bits(table), _fit_bits(observed)
    if torch is None:
        result = _cpu(candidates, labels, batch)
    else:
        result = _cuda(candidates, labels, batch, torch)
        if verify:
            np.testing.assert_array_equal(result, _cpu(candidates, labels, batch))
    _check(candidates, labels, result)
    return tuple(result[:, :, k] for k in range(3))
