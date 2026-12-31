"""One-group training prefetch and paired augmentations for 175."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event
from time import perf_counter

import numpy as np

if __package__:
    from . import data175 as data
    from .guard import check
else:
    import data175 as data
    from guard import check


GROUP = 8
SIDE = data.SIDE
CENTERS = 2 * np.arange(SIDE, dtype=np.intp) + 1


def _decode(tape, indices, stop):
    before = perf_counter()
    records = []
    for index in indices:
        if stop.is_set():
            break
        records.append(tape.read(index))
    return records, perf_counter() - before


@contextmanager
def prefetch(tape, groups):
    """Yield (records, worker wall seconds, foreground wait seconds) in order.

    Only the consumer advances the source schedule. At most one subsequent
    group can be submitted. A stop finishes at most the active recording.
    """
    source = iter(groups)
    stop = Event()

    def submit():
        try:
            group = next(source)
        except StopIteration:
            return None
        check(0 < len(group) <= GROUP)
        indices = tuple(group)
        check(all((type(i) is int or isinstance(i, np.integer))
                  and 0 <= int(i) < tape.train_count for i in indices))
        ids = tuple(map(int, indices))
        check(len(set(ids)) == len(ids))
        return worker.submit(_decode, tape, ids, stop)

    def batches():
        pending = submit()
        while pending is not None:
            started = perf_counter()
            records, decode_s = pending.result()
            wait_s = perf_counter() - started
            pending = submit()
            yield records, decode_s, wait_s
            del records

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='decode175') as worker:
        iterator = batches()
        try:
            yield iterator
        finally:
            stop.set()
            iterator.close()


def _transform(src, dst, indices):
    # Apply the same grid to every channel and tick, writing directly to
    # the batch buffer. The grid has only SIDE**2 integer entries.
    np.take(src.reshape(-1, SIDE**2), indices, axis=1,
            out=dst.reshape(-1, SIDE**2), mode='clip')


def augment(batch, epoch, first, h, sample, *, allow_flip=True):
    """Training only. Each row has its own spatial view and waveform gain.

    Each of the eight sources contributes n//8 consecutive starts.
    Each start's draws therefore also agree across microbatch sizes.
    """
    x, sound, text, horizon, y, target = batch
    n = len(x)
    check(n in (8, 16, 32) and h in data.HORIZONS
          and x.shape == (n, data.PAST, 3, SIDE, SIDE) and y.shape == (n, 3, SIDE, SIDE)
          and sound.shape == (n, data.PAST, data.SAMPLES) and target.shape == (n, data.SAMPLES)
          and x.dtype == sound.dtype == y.dtype == target.dtype == np.float32
          and text.shape == (n, data.TEXT) and horizon.shape == (n,) and (horizon == h).all()
          and first >= 0 and sample >= 0)
    images, future = np.empty_like(x, order='C'), np.empty_like(y, order='C')
    gains = np.empty(n, np.float32)
    # Negative epochs are reserved for calibration. One generator per
    # start advances in source order, independent of microbatch packing.
    per_source = n//GROUP
    rngs = [np.random.default_rng([175, 2, int(epoch) & 0xffffffff,
                                   int(first), int(h), int(sample)+j])
            for j in range(per_source)]
    for i in range(n):
        rng = rngs[i % per_source]
        side = int(rng.integers(84, SIDE+1))
        top, left = rng.integers(0, SIDE+1-side, size=2)
        flip = bool(rng.integers(2)) and allow_flip and not text[i].any()
        gains[i] = rng.uniform(.85, 1.15)
        # Nearest-neighbor sampling at pixel centers. No hidden frame
        # statistics select the crop, reflection or amplitude.
        grid = CENTERS * side // (2*SIDE)
        columns = grid[::-1] if flip else grid
        indices = ((grid[:, None]+top)*SIDE + columns+left).ravel()
        _transform(x[i], images[i], indices)
        _transform(y[i], future[i], indices)
    audio = sound * gains[:, None, None]
    later = target * gains[:, None]
    np.clip(audio, -1, 1, out=audio)
    np.clip(later, -1, 1, out=later)
    return images, audio, text, horizon, future, later
