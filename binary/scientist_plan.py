"""024. Search all four-command experiments and goal trajectories.

The only inputs are tabulated candidate responses and, for a goal, the
desired horizontal displacement. NumPy and CUDA use the same int64 grid.
"""
from itertools import product

import numpy as np


Q = 4096
ACTIONS = np.array(list(product(range(5), repeat=4)), np.int64)
SIGNAL = np.empty_like(ACTIONS)
_state = np.zeros(len(ACTIONS), np.int64)
for _t in range(4):
    # Starting at zero, the four halvings are exact on the 1/32 grid.
    _state = (_state + 16*(ACTIONS[:, _t]-2)) // 2
    SIGNAL[:, _t] = _state
_INDEX = abs(SIGNAL)
_SIGN = np.sign(SIGNAL)
_NOISE = 5*(2*np.eye(4, dtype=np.int64)-np.eye(4, k=1, dtype=np.int64)
           -np.eye(4, k=-1, dtype=np.int64))


def _validated(values, bound):
    arr = np.asarray(values)
    if arr.dtype.kind not in 'iuf' or not arr.size:
        raise ValueError('Expected a nonempty array of real numbers')
    arr = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(arr).all() or np.max(abs(arr)) > bound:
        raise ValueError('Outside the fixed-point planner range')
    return arr


def _fixed(values, bound):
    arr = _validated(values, bound)
    # Quantize before transfer. Round each displacement to nearest, ties to even.
    return np.rint(arr*Q).astype(np.int64)


def _plan(curves, target, torch):
    index, sign = _INDEX, _SIGN
    if torch is not None:
        def device(a):
            return torch.from_numpy(a).to('cuda')
        curves, index, sign = map(device, (curves, index, sign))
        if target is not None:
            target = device(target)

    delta = curves[..., index]*sign
    if target is None:
        x = delta.cumsum(-1)
        # sum_{i<j}(x_i-x_j)^2 = K sum_i x_i^2 - (sum_i x_i)^2.
        # At most 66 pairs, 4 prefixes, |x_i-x_j| <= 2*4*4*Q.
        total = x.sum(1)
        result = (curves.shape[1]*(x*x).sum(1) - total*total).sum(-1)
    else:
        error = delta.sum(-1) - target[:, None]
        result = error*error
    return result if torch is None else result.cpu().numpy()


def _search(curves, target, torch, verify):
    result = _plan(curves, target, torch)
    if verify and torch is not None:
        np.testing.assert_array_equal(result, _plan(curves, target, None), strict=True)
    return result


def scores(curves, torch=None, verify=False):
    """Maximize cumulative committee disagreement with argmax(axis=1).

    Supply N by K by 33 samples of odd responses h(j/32), for 2 to 12
    competing explanations. The odd extension gives zero at zero. Each
    row returns all 625 scores in ACTIONS order, in units of Q**-2.
    """
    fixed = _fixed(curves, 4)
    if fixed.ndim != 3 or not 2 <= fixed.shape[1] <= 12 or fixed.shape[2] != 33:
        raise ValueError('Expected an N by K by 33 committee with 2 to 12 members')
    return _search(fixed, None, torch, verify)


def _volume(diff, torch):
    index, sign, noise = _INDEX, _SIGN, _NOISE
    if torch is not None:
        diff, index, sign, noise = (torch.from_numpy(x).to('cuda')
                                    for x in (diff, index, sign, noise))
    # N by 5 pairs by 625 trials by 4 displacements. Sum outer products
    # over pairs to form the Gram matrix without an int64 matrix multiply.
    d = diff[..., index]*sign
    g = (d[..., :, None]*d[..., None, :]).sum(1) + noise

    def minor(i, j, k):
        return g[..., i, j]*g[..., i+1, k] - g[..., i, k]*g[..., i+1, j]

    # Expand along the first two rows. Every intermediate fits int64,
    # since each determinant contains 24 products bounded by 11530**4.
    det = (minor(0, 0, 1)*minor(2, 2, 3) - minor(0, 0, 2)*minor(2, 1, 3)
           + minor(0, 0, 3)*minor(2, 1, 2) + minor(0, 1, 2)*minor(2, 0, 3)
           - minor(0, 1, 3)*minor(2, 0, 2) + minor(0, 2, 3)*minor(2, 0, 1))
    return det if torch is None else det.cpu().numpy()


def volume(curves, torch=None, verify=False):
    """Maximize the joint information in four measured displacements.

    Each adjacent pair among ten curves supplies one signed variation.
    The tridiagonal accounts for shared frames in consecutive differences.
    Return exact Gram determinants in ACTIONS order.
    """
    arr = _validated(curves, 4)
    if arr.ndim != 3 or arr.shape[1:] != (10, 33):
        raise ValueError('Expected five adjacent pairs of 33-point curves')
    diff = np.rint(64*(arr[:, 0::2]-arr[:, 1::2])).clip(-48, 48).astype(np.int64)
    result = _volume(diff, torch)
    if verify and torch is not None:
        np.testing.assert_array_equal(result, _volume(diff, None), strict=True)
    return result


def goals(curves, target, torch=None, verify=False):
    """Minimize squared endpoint error with argmin(axis=1), without wrapping.

    Supply N by 33 fitted responses and N target displacements in [-32,32].
    Each row returns all 625 costs in ACTIONS order, in units of Q**-2.
    """
    fixed, desired = _fixed(curves, 4), _fixed(target, 32)
    if fixed.ndim != 2 or fixed.shape[1] != 33 or desired.shape != (len(fixed),):
        raise ValueError('Expected one target displacement per 33-point response')
    return _search(fixed, desired, torch, verify)
