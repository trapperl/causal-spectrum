"""Direct integer camera lookup on the original 64 by 64 RGB instrument.

The direct bank uses observed absolute tilts. An optional sparse calibration
supplies extra templates by cyclic bisection. Hidden frames have no readout.
The renderer and the conversion of ticks into radians live outside this file.
"""
import numpy as np

from effect_rows import EffectTable
from link_spectrum import TICK, markers, wrap

SAMPLES = 16384


def calibration_labels(n=SAMPLES):
    """One joint calibration image supplies one label for each marker."""
    if type(n) is not int or not 64 <= n <= 65536 or TICK % n:
        raise ValueError('expected a power of two between 64 and 65536')
    t = np.arange(n, dtype=np.int64)
    return np.column_stack((t, (39*t) % n)) * (TICK // n)


class _Readout:
    def __init__(self, raw, labels):
        # A measurement is the joint (x,y) answer for one absolute tilt.
        # On an exact collision retain the alias and resolve the tie by the
        # smaller label. The camera alone cannot distinguish those labels.
        table = EffectTable((0,))
        for i in labels.argsort(kind='stable'):
            table.add(int(labels[i]), 0, tuple(map(int, raw[i])))
        table.freeze()
        reps = table.representatives()
        self.audit = table.audit()
        self.aliases = [(int(x), reps[table.label(int(x))]) for x in labels
                        if int(x) != reps[table.label(int(x))]]
        self.labels = np.array(reps, dtype=np.int64)
        self.xy = np.array([table.row(x, 0)[0][0] for x in reps], dtype=np.int64)
        self.center = raw.sum(axis=0) // len(raw)
        self.order = [col.argsort(kind='stable') for col in self.xy.T]
        self.keys = [self.xy[order, j] for j, order in enumerate(self.order)]

    def _full(self, xy):
        out = np.empty(len(xy), dtype=np.int64)
        for start in range(0, len(xy), 32):
            batch = xy[start:start+32]
            cost = ((batch[:, 0, None] - self.xy[:, 0])**2
                    + (batch[:, 1, None] - self.xy[:, 1])**2)
            out[start:start+len(batch)] = self.labels[cost.argmin(axis=1)]
        return out

    def nearest(self, xy):
        # Search one coordinate within a small window. If an example lies
        # within the corresponding disk, no point outside the window can
        # beat it. Otherwise search every example. Axis choice affects cost
        # only. Distances use the original coordinates (1/4096 pixel).
        radius = 128
        axis = abs(xy - self.center).argmin(axis=1)
        out = np.empty(len(xy), dtype=np.int64)
        for j in (0, 1):
            ids = np.flatnonzero(axis == j)
            if not len(ids):
                continue
            pos = xy[ids, j]
            lo = np.searchsorted(self.keys[j], pos-radius)
            hi = np.searchsorted(self.keys[j], pos+radius, side='right')
            width = int((hi-lo).max())
            if not width or width > 128:
                out[ids] = self._full(xy[ids])
                continue
            # Padding with real entries can only improve the upper bound.
            picks = self.order[j][np.minimum(lo[:, None]+np.arange(width),
                                              len(self.labels)-1)]
            cost = ((xy[ids, 0, None] - self.xy[picks, 0])**2
                    + (xy[ids, 1, None] - self.xy[picks, 1])**2)
            # Resolve equal distances by label, independently of search axis.
            best = (cost*TICK + self.labels[picks]).min(axis=1)
            out[ids] = best % TICK
            missed = ids[best // TICK > radius*radius]
            if len(missed):
                out[missed] = self._full(xy[missed])
        return out


class View:
    def __init__(self, images, labels):
        self._fit(markers(images), labels)

    def _fit(self, raw, labels):
        if (not isinstance(labels, np.ndarray) or labels.dtype.kind not in 'iu'
                or labels.shape != (len(raw), 2)):
            raise ValueError('expected two integer labels per calibration frame')
        required = calibration_labels(len(raw))[:, 0]
        if any(not np.array_equal(np.sort(v), required) for v in labels.T):
            raise ValueError('both absolute angle grids must be complete')
        self.readouts = [_Readout(raw[:, i], labels[:, i]) for i in (0, 1)]

    def observe(self, images):
        xy = markers(images)
        q, second = [bank.nearest(xy[:, j]) for j, bank in enumerate(self.readouts)]
        return wrap(np.column_stack((q, second-q)))

    def audit(self):
        return dict(frames=self.readouts[0].audit['observations'],
                    readouts=[bank.audit.copy() for bank in self.readouts])


def fit_stream(render, n=SAMPLES, block=256):
    """render(integer_absolute_labels) returns a batch of RGB bytes."""
    if type(block) is not int or block < 1:
        raise ValueError('expected a positive integer block size')
    grid = calibration_labels(n)
    raw = np.vstack([markers(render(grid[j:j+block])) for j in range(0, n, block)])
    view = View.__new__(View)
    view._fit(raw, grid)
    return view


class _SyntheticView(View):
    def audit(self):
        # Keep empirical counts separate from lookup table entries.
        lookup = super().audit()
        measured = self.measured.audit()
        return dict(**measured, lookup_entries_per_link=lookup['frames'],
                    synthesized_per_link=lookup['frames'] - measured['frames'],
                    lookup_merges=[r['merged'] for r in lookup['readouts']])


def synthesized(render, n=512):
    """Assume nearby absolute tilts have nearby marker vectors on a cycle.

    Take five rounds of midpoints around each ordered marker table. Each
    round doubles an implicit common denominator. Round once, at the end.
    Only the original n images provide measurements. Lookup is unchanged.
    """
    labels = calibration_labels(n)
    dense = calibration_labels(n*32)[:, 0]
    raw = markers(render(labels))
    view = _SyntheticView.__new__(_SyntheticView)
    view.measured = View.__new__(View)
    view.measured._fit(raw, labels)
    ordered = np.stack([raw[labels[:, j].argsort(), j] for j in (0, 1)], axis=1)
    for _ in range(5):
        pair = ordered + np.roll(ordered, -1, axis=0)
        ordered = np.stack((ordered*2, pair), axis=1).reshape(-1, 2, 2)
    view._fit((ordered+16)//32, np.column_stack((dense, dense)))
    return view
