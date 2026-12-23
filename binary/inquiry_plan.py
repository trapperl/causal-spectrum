"""Fixed-point planning in the learned symbolic world. CPU and CUDA use int64."""
import numpy as np

import glide_plan as base
from inquiry_math import MAX, _check_codes


def _round(raw, shift):
    return (raw+((1 << (shift-1))-1)+((raw >> shift) & 1)) >> shift


def _costs(arrays, torch):
    if torch is not None:
        arrays = [torch.from_numpy(a).to('cuda') for a in arrays]
    w, p, v, offset, goal, trig, gain, freq, select, gate = arrays
    n = len(p)
    total = p[..., 0]*0
    mask = base.PERIOD-1
    for _ in range(4):
        phase = trig[p].reshape(n, -1, 4)
        drift = v[..., :1]*w[:, None, 1]+v[..., 1:]*w[:, None, 2]
        for k in range(4):
            drift += phase[..., k:k+1]*w[:, None, k+5]
        raw = drift[:, :, None, :]+offset[:, None, :, :]
        # Phase and velocity terms shared across each node's five children.
        indices = (p[..., 0:1]*freq[:, None, :, 0] + p[..., 1:2]*freq[:, None, :, 1]
                   + freq[:, None, :, 2]) & mask
        vel = (v[..., 0:1]*select[:, None, :, 0]+v[..., 1:2]*select[:, None, :, 1]
               + select[:, None, :, 2])
        value = _round(trig[indices, 0]*vel, 8)
        for j in range(MAX):
            contribution = value[..., j:j+1]*gain[:, None, j]
            raw += contribution[:, :, None, :]*gate[:, None, j, :, None]
        speed = _round(raw, base.SHIFT).clip(-base.MAX_SPEED, base.MAX_SPEED)
        p = ((p[:, :, None, :]+speed) & mask).reshape(n, -1, 2)
        v = speed.reshape(n, -1, 2)
        delta = ((p-goal+base.PERIOD//2) & mask)-base.PERIOD//2
        total = (total[:, :, None]+base._norm2(delta).reshape(n, -1, 5)).reshape(n, -1)
    total += base.BRAKE*base._norm2(v)
    return total if torch is None else total.cpu().numpy()


def costs(weights, code, p, v, target, torch=None, verify=False):
    n = len(p)
    _check_codes(code, n)
    if (weights.shape != (n, 9+MAX, 2) or not np.isfinite(weights).all()
            or abs(weights).max() > 64 or abs(v).max() > 32):
        raise ValueError('Outside the fixed-point planner range')
    main = base._inputs(weights[:, :9], p, v)
    gain = np.rint(weights[:, 9:]*base.COEFF).astype(np.int64)
    freq = code[:, :, :3].astype(np.int64)
    freq[:, :, 2] *= base.PERIOD//4
    select = np.array([[0, 0, base.SCALE], [1, 0, 0], [0, 1, 0]], np.int64)[code[..., 3]]
    gate = np.column_stack((np.ones(5, np.int64), base.ACTIONS)).T[code[..., 4]]
    arrays = (*main, base._points(target, n), base.TRIG, gain, freq, select, gate)
    result = _costs(arrays, torch)
    if verify and torch is not None:
        np.testing.assert_array_equal(result, _costs(arrays, None), strict=True)
    return result
