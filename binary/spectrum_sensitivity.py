"""What evidence supports a particular forecast on a stationary 24×24 map?

An occupied origin matters when at least one of its two neighbors along the
commanded axis is empty. At the first such use of an unmeasured sign, reverse
that sign alone. All earlier states stay equal. The number of proposals to an
empty neighbor changes by one. At most two sources can propose, so arrival is
the parity of that number. The neighbor's next state must change, even when
there is a competing proposal.

Conversely, a source with two occupied neighbors cannot move or contribute
to an empty destination. Absent sources make no proposals. Induction therefore
shows that fixing all the marked signs suffices to reproduce the entire path
for *every* assignment of the rest. Necessity assumes unmeasured signs can
vary independently. Endpoints can agree again after paths diverge.
"""
import numpy as np

import world126


BOARD = (24, 24)
SHAPE = BOARD+(2,)


def _binary(value, shape):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in 'bui' or ((x != 0) & (x != 1)).any():
        raise ValueError(f'Expected binary data with shape {shape}')
    return x.astype(bool, copy=False)


def _trace(start, commands, forecast):
    start = _binary(start, BOARD)
    commands = tuple(commands)
    if any(not isinstance(b, (int, np.integer, np.bool_)) or b not in (0, 1)
           for b in commands):
        raise ValueError('Expected binary commands')
    path = _binary(forecast, (len(commands),)+BOARD)
    # Record the first sensitive use so that a changed map only needs to
    # simulate the suffix starting at that time. Unused signs sort last.
    first = np.full(SHAPE, len(commands), dtype=np.intp)
    for i, cmd in enumerate(commands):
        x = path[i-1] if i else start
        b = int(cmd)
        occupied = np.roll(x, 1, axis=1-b) & np.roll(x, -1, axis=1-b)
        entries = first[..., b]
        entries[x & ~occupied & (entries == len(commands))] = i
    return start, tuple(map(int, commands)), path, first


def dependencies(start, commands, forecast):
    """Return the exact path support for a valid forecast excluding the start."""
    _, commands, _, first = _trace(start, commands, forecast)
    return first < len(commands)


def impact(links, start, commands, forecast, measured):
    """Endpoint Hamming distances for individual unmeasured sign reversals.

    Each alternative is a fixed map for the entire rollout. Scores describe
    single changes, so adding them is only a heuristic for multiple changes.
    """
    links = _binary(links, SHAPE)
    measured = _binary(measured, SHAPE)
    start, commands, path, first = _trace(start, commands, forecast)
    result = np.zeros(SHAPE, dtype=np.int64)
    sites = np.flatnonzero((first < len(commands)) & ~measured)
    times = first.ravel()[sites]
    order = np.argsort(times, stable=True)
    sites, times = sites[order], times[order]

    # Keep a baseline lane to verify each supplied state. Start each
    # alternative at its first sensitive use and keep the flipped sign.
    maps = np.broadcast_to(links, (len(sites)+1,)+SHAPE).copy()
    maps.reshape(len(maps), -1)[np.arange(1, len(maps)), sites] ^= True
    boards = np.empty((len(maps),)+BOARD, dtype='u1')
    boards[0] = start
    active = 1
    for i, b in enumerate(commands):
        count = 1+int(times.searchsorted(i, side='right'))
        boards[active:count] = boards[0]
        active = count
        boards[:active] = world126.predict(boards[:active], maps[:active], b)
        if not np.array_equal(boards[0], path[i]):
            raise ValueError('Forecast disagrees with the supplied map')
    result.ravel()[sites] = np.count_nonzero(boards[1:] != boards[0], axis=(1, 2))
    return result
