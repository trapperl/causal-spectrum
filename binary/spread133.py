"""133. Score the closed-loop forecast and diagnose spatial and temporal errors."""
import numpy as np

import motion129 as motion
from world129 import HORIZON, N


def _rows(x):
    """Pack each 24-site row in the low bits of a 32-bit word."""
    bits = np.packbits(x, axis=-1, bitorder='little')
    words = np.zeros(x.shape[:-1], dtype='<u4')
    words[..., None].view('u1')[..., :3] = bits
    return words


def _advance(x, plus, vertical):
    """Boolean graph 110 over packed rows. Wrap shifts at bit 24 or row 24."""
    def shift(z, d):
        if d > 0:
            h = ((z << 1) & 0xffffff) | (z >> 23)
        else:
            h = (z >> 1) | ((z & 1) << 23)
        return np.where(vertical, np.roll(z, d, axis=-1), h)
    a = shift(x & plus, 1)
    b = shift(x & ~plus, -1)
    blocked = x | (a & b)
    stays = (plus & shift(blocked, -1)) | (~plus & shift(blocked, 1))
    return (x & stays) | (~x & (a ^ b))


def _packed(e, maps):
    motion._check_graph()
    horizontal, vertical = (_rows(maps[..., i]) for i in (0, 1))
    truth = e.start
    forecast = actual = _rows(truth)[:, None]
    for i, bit in enumerate(e.commands.T):
        v = bit[:, None, None]
        plus = np.where(v, vertical, horizontal)
        forecast = _advance(forecast, plus, v)
        replay = forecast if i == 0 else _advance(actual, plus, v)
        truth = motion.step_np(truth, e.labels, bit)
        actual = _rows(truth)[:, None]
        yield forecast ^ actual, replay ^ actual


def _plain(e, maps):
    truth, forecast = e.start, e.start[:, None]
    for i, bit in enumerate(e.commands.T):
        forecast = motion.forecast_np(forecast, maps, bit[:, None])
        replay = forecast if i == 0 else motion.forecast_np(truth[:, None], maps, bit[:, None])
        truth = motion.step_np(truth, e.labels, bit)
        yield forecast ^ truth[:, None], replay ^ truth[:, None]


def measure_reference(e, maps):
    """Use the original 110 forecast graph directly on unpacked arrays."""
    return _measure(e, maps, _plain, lambda x: x.sum((2, 3)))


def measure(e, maps):
    """Use an equivalent bitwise specialization over all policies."""
    return _measure(e, maps, _packed, lambda x: np.bitwise_count(x).sum(-1, dtype=np.int64))


def _measure(e, maps, rollouts, count):
    """Report integer counts per world and policy. Only curve also has a time axis.

    The diagnostic replay starts each step from truth. Its output never enters
    the self-fed trajectory. A self-fed error absent in that replay depends on
    the previous forecast state. A replay error absent in the forecast is a
    cancellation. These counts describe mismatches at cells, not grain tracks.
    """
    if (maps.ndim != 5 or maps.dtype != np.bool_ or maps.shape[2:] != (N, N, 2)
            or not maps.shape[0] or not maps.shape[1]):
        raise ValueError('Expected Boolean maps [world, policy, y, x, direction]')
    b, a = maps.shape[:2]
    if (e.labels.shape != (b, N, N, 2) or e.labels.dtype != np.bool_
            or e.start.shape != (b, N, N) or e.start.dtype != np.bool_
            or e.commands.shape != (b, HORIZON) or e.commands.dtype.kind not in 'biu'
            or not np.isin(e.commands, (0, 1)).all()):
        raise ValueError('Invalid labels, starting boards or commands')

    wrong = maps ^ e.labels[:, None]
    sites = wrong.any(axis=-1)
    # Count each unordered four-neighbor pair once, including both seams.
    pairs = sum((sites & np.roll(sites, 1, axis)).sum((2, 3)) for axis in (2, 3))
    curve = np.empty((b, a, HORIZON), np.int64)
    persistent = np.zeros((b, a), np.int64)
    direct = np.zeros_like(persistent)
    overlap = np.zeros_like(persistent)
    previous = 0
    for i, (miss, single) in enumerate(rollouts(e, maps)):
        curve[..., i] = count(miss)
        persistent += count(miss & previous)
        direct += count(single)
        overlap += count(miss & single)
        previous = miss

    errors = curve.sum(-1)
    bad = curve > 0
    first_bad = np.where(errors > 0, bad.argmax(-1)+1, 0)
    rejoined = (bad[..., :-1] & ~bad[..., 1:]).sum(-1)
    # The initial boards coincide. Each new cell mismatch is later resolved
    # exactly once or survives at the final step.
    new = errors-persistent
    return dict(curve=curve, errors=errors, link_errors=wrong.sum((2, 3, 4)),
                wrong_sites=sites.sum((2, 3)), wrong_pairs=pairs,
                first_bad=first_bad, rejoined=rejoined,
                new=new, persistent=persistent, resolved=new-curve[..., -1],
                direct=direct, propagated=errors-overlap, canceled=direct-overlap)
