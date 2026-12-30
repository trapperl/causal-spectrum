"""Private, single-pass evidence for 174. Publication replaces each source's vote."""
from hashlib import sha256

import numpy as np

if __package__:
    from .memory import DELAYS, Memory
    from .regrow import regrow
else:
    from memory import DELAYS, Memory
    from regrow import regrow


TRAIN, GROUP, WINDOWS = 1200, 8, 24
# 64 AV bits, eight caption bits, one availability byte and two outcomes.
SHAPE = (len(DELAYS), WINDOWS, 12)


def _require(ok):
    if not ok:
        raise ValueError('invalid pass evidence or cursor')


def _integer(n):
    _require(type(n) is int or isinstance(n, np.integer))
    return int(n)


def _validate(rows):
    present = rows[..., 9]
    _require((present <= 1).all() and (present == present[:, :1, :1]).all())
    missing = present == 0
    _require(not rows[..., 8][missing].any() and not rows[..., 11][missing].any())


class PassBank:
    """The previous memory alone serves predictions until all sources arrive.

    order is the full shuffled schedule of training ordinals, in intact groups
    of eight. No source ordinal enters an observation or a future outcome.
    """
    def __init__(self, epoch, order):
        self.epoch = _integer(epoch)
        order = np.asarray(order)
        _require(self.epoch >= 0 and order.shape == (TRAIN,) and order.dtype.kind in 'iu'
                 and np.array_equal(np.sort(order), np.arange(TRAIN)))
        self._order = order.astype(np.int64, copy=True)
        groups = self._order.reshape(-1, GROUP)
        _require(np.array_equal(groups, groups[:, :1]+np.arange(GROUP)))
        self._signature = sha256(b'pass-174\0' + self._order.astype('<u2').tobytes()).digest()
        self._rows = np.zeros((TRAIN, *SHAPE), np.uint8)
        self.cursor = 0

    def observe(self, pending, first):
        """Commit all four horizons atomically. first is the actual recording ID."""
        first = _integer(first)
        _require(self.cursor < TRAIN and first == self._order[self.cursor]
                 and set(pending) == set(DELAYS))
        n = GROUP*WINDOWS
        expected = np.repeat(np.arange(first, first+GROUP), WINDOWS)
        block = np.empty((GROUP, *SHAPE), np.uint8)
        for j, h in enumerate(DELAYS):
            (full, av), (joint, caption), src, present = pending[h]
            _require(src.dtype == np.int64 and src.shape == (n,)
                     and present.dtype == np.bool_ and present.shape == (n,)
                     and joint.dtype == caption.dtype == np.uint8
                     and joint.shape == caption.shape == (n,)
                     and full.dtype == av.dtype == np.uint8 and full.shape == (n, 73)
                     and (full <= 1).all() and np.array_equal(full[:, :64], av)
                     and np.array_equal(full[:, 72], present))
            # Preserve window order within each source, even for mixed batches.
            idx = np.argsort(src, kind='stable')
            _require(np.array_equal(src[idx], expected))
            rows = np.empty((n, 12), np.uint8)
            rows[:, :10] = np.packbits(full, axis=1, bitorder='little')
            rows[:, 10] = joint
            rows[:, 11] = np.where(present, caption, 0)
            block[:, j] = rows[idx].reshape(GROUP, WINDOWS, 12)
        _validate(block)
        self._rows[first:first+GROUP] = block
        self.cursor += GROUP

    def rows(self, scope_index):
        """Fresh copies in canonical (actual recording, window) order."""
        index = _integer(scope_index)
        _require(self.cursor == TRAIN and 0 <= index < 2*len(DELAYS))
        caption = index % 2
        rows = self._rows[:, index//2].reshape(-1, 12)
        src = np.repeat(np.arange(TRAIN, dtype=np.int64), WINDOWS)
        if caption:
            keep = rows[:, 9] != 0
            rows, src = rows[keep], src[keep]
        x = np.unpackbits(rows[:, :10], axis=1, count=64 if caption else 73, bitorder='little')
        return x, rows[:, 10+caption].copy(), src

    def publish(self, previous_memory, library, budget, check=lambda: None):
        """Return a complete replacement and eight reports. Never append replay votes."""
        # A new 175 pair starts with a calibrated anchor and no votes.
        initial = (self.epoch == 0 and previous_memory.end == 128 and
                   previous_memory.noise.stats()['sources'] == 0 and
                   all(not s.graph.live and not s.counts.any() for s in previous_memory.scopes))
        _require(self.cursor == TRAIN and (previous_memory.end == TRAIN or initial)
                 and len(previous_memory.scopes) == 2*len(DELAYS))
        fresh = Memory(library)
        reports, evidence = [], []
        for scope, old in zip(fresh.scopes, previous_memory.scopes):
            check()
            x, y, src = self.rows(scope.index)
            # A role can survive or gain descendants. Its witnesses are
            # remeasured from this snapshot, independently of training order.
            scope.graph, stats = regrow(old.graph, x, y, src, self.epoch, budget)
            reports.append(stats)
            evidence.append((scope, x, y, np.searchsorted(src, np.arange(TRAIN+1))))
        # Keep the actual 173 counting, W and noise procedures. Even a source
        # with no caption advances its panel once, with zero caption votes.
        for i in range(TRAIN):
            if i % 32 == 0:
                check()
            for scope, x, y, ends in evidence:
                a, b = ends[i:i+2]
                hist = scope.hist(x[a:b], y[a:b])
                for j in range(6):
                    fresh.noise.observe(scope.index*6+j, i, hist[j])
        fresh.end = TRAIN
        check()
        return fresh, reports

    def state_dict(self):
        # Serialize only committed groups. At 1,200 records this is 1.32 MiB.
        data = self._rows[self._order[:self.cursor]].tobytes()
        # Protocol 2 encodes b'' via a global constructor rejected by the
        # weights-only reader. None denotes the initial zero-row census.
        return dict(version=1, epoch=self.epoch, order=self._signature, cursor=self.cursor,
                    data=data if self.cursor else None, sha256=sha256(data).digest())

    def load_state_dict(self, state, cursor):
        cursor = _integer(cursor)
        _require(0 <= cursor <= TRAIN and cursor % GROUP == 0
                 and state.get('version') == 1 and state.get('epoch') == self.epoch
                 and state.get('order') == self._signature and state.get('cursor') == cursor)
        _require('data' in state)
        data = state['data']
        if cursor == 0 and data is None:
            data = b''
        _require(type(data) is bytes and len(data) == cursor*int(np.prod(SHAPE))
                 and sha256(data).digest() == state.get('sha256'))
        rows = np.frombuffer(data, np.uint8).reshape(cursor, *SHAPE)
        _validate(rows)
        self._rows.fill(0)
        self._rows[self._order[:cursor]] = rows
        self.cursor = cursor
