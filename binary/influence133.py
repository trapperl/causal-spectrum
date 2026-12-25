"""133. Count visits, pivotal proposals and times of first divergence on proxy paths."""
import numpy as np

import motion129
from world129 import HORIZON, N


def _pack(a):
    """Pack axis 1 (independent proxy paths) into 32-bit words on the last axis."""
    data = np.packbits(np.moveaxis(a, 1, -1), axis=-1, bitorder='little')
    if data.shape[-1] % 4:
        data = np.pad(data, [(0, 0)]*(data.ndim-1)+[(0, -data.shape[-1] % 4)])
    return np.ascontiguousarray(data).view('<u4')


def _advance(occupied, plus, axis):
    """Graph 110's Boolean step from motion129.forecast, one bit per proxy path."""
    a = np.roll(occupied & plus, 1, axis)
    b = np.roll(occupied & ~plus, -1, axis)
    blocked = occupied | (a & b)
    stays = (plus & np.roll(blocked, -1, axis)) | (~plus & np.roll(blocked, 1, axis))
    after = (occupied & stays) | (~occupied & (a ^ b))

    # Reversing a proposal toggles arrival parity at both possible landings.
    # A free landing must change, even when another sender also targets it.
    # If both are occupied neither can receive a proposal and nothing changes.
    active = occupied & ~(np.roll(occupied, 1, axis) & np.roll(occupied, -1, axis))
    return after, active


def signals(links, start, commands):
    """Return three integer [B,24,24,2] scores on K imagined paths per map.

    links is the Boolean pre-question estimate. start [B,K,24,24] and commands
    [B,K,16] supply independent simulations. Frequency counts uses of a link.
    Influence counts uses where reversing that proposal changes the next board.
    Temporal adds 17-t for the first such step t in each path (zero if absent).
    Until this step, flipping just that one bit of the map keeps both boards
    identical. Later changes can cancel, so the temporal score measures time
    remaining at first divergence, not the eventual number of differing cells.
    """
    links, start, commands = map(np.asarray, (links, start, commands))
    if (links.ndim != 4 or links.shape[1:] != (N, N, 2) or not len(links)
            or start.ndim != 4 or start.shape[0] != len(links) or not start.shape[1]
            or start.shape[2:] != (N, N) or commands.shape != (*start.shape[:2], HORIZON)
            or links.dtype != np.bool_ or start.dtype != np.bool_
            or commands.dtype.kind not in 'biu' or ((commands != 0) & (commands != 1)).any()):
        raise ValueError('Expected Boolean maps and starts with binary command sequences')
    motion129._check_graph()
    x = _pack(start)
    vertical = _pack(commands)
    positive = [np.where(links[..., b, None], np.uint32(0xffffffff), np.uint32(0))
                for b in (0, 1)]
    seen = [np.zeros_like(x) for _ in range(2)]
    scores = np.zeros((3, 2, *x.shape), np.int32)
    for t in range(HORIZON):
        v = vertical[:, t, None, None, :]
        out = np.zeros_like(x)
        for b, selected in enumerate((~v, v)):
            occupied = x & selected
            after, active = _advance(occupied, positive[b], 2-b)
            out |= after
            seen[b] |= active
            scores[0, b] += np.bitwise_count(occupied)
            scores[1, b] += np.bitwise_count(active)
            # Each path contributes on every step from its first active use.
            scores[2, b] += np.bitwise_count(seen[b])
        x = out
    return tuple(scores.sum(axis=-1, dtype=np.int64).transpose(0, 2, 3, 4, 1))
