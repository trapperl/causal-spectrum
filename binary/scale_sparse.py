"""077. Exact six-prefix byte tables with only nonzero class votes stored."""
from dataclasses import dataclass
from hashlib import sha256
import struct

import numpy as np

from shared_tables import SCALE, SHRINK


WIDTH = 6
BATCH = 8192
BIAS = 32768


def _check(x):
    if (not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.ndim != 2 or
            x.shape[1] != WIDTH or not 0 < len(x) <= 2**24):
        raise ValueError('Expected one six-byte input per example')


def _cpu_table(prefix, labels):
    # At most 48 input bits plus 8 target bits. Even the exclusive upper
    # lookup bound (2**56) fits in a signed 64-bit integer.
    keys, counts = np.unique((prefix << 8) + labels, return_counts=True)
    context = keys >> 8
    first = np.r_[0, np.flatnonzero(context[1:] != context[:-1])+1]
    sizes = np.diff(np.r_[first, len(keys)])
    support = np.repeat(np.add.reduceat(counts, first), sizes)
    unit = SCALE * counts // (support + SHRINK)
    # Compute support before discarding votes that round to zero.
    keep = unit != 0
    return keys[keep], (unit[keep]-BIAS).astype(np.int16), len(first)


def _cpu_fit(x, y):
    labels = y.astype(np.int64)
    prior = 1 + SCALE * np.bincount(labels, minlength=256) // len(y)
    prefix = np.zeros(len(y), dtype=np.int64)
    tables = []
    for col in x.T:
        prefix <<= 8
        prefix += col
        tables.append(_cpu_table(prefix, labels))
    return prior, tables


def _tensor(a):
    import torch
    return torch.from_numpy(a.astype(np.int64, order='C', copy=True)).to('cuda')


def _cuda_table(prefix, labels):
    import torch
    keys, counts = torch.unique((prefix << 8) + labels, sorted=True, return_counts=True)
    contexts, row = torch.unique_consecutive(keys >> 8, return_inverse=True)
    sizes = torch.zeros_like(contexts).scatter_add_(0, row, counts)
    unit = torch.div(SCALE * counts, sizes.index_select(0, row) + SHRINK, rounding_mode='floor')
    keep = unit != 0
    return keys[keep], (unit[keep]-BIAS).to(torch.int16), len(contexts)


def _cuda_fit(x, y):
    import torch
    columns, labels = _tensor(x.T), _tensor(y)
    freq = torch.zeros(256, dtype=torch.int64, device='cuda')
    freq.scatter_add_(0, labels, torch.ones_like(labels))
    prior = 1 + torch.div(SCALE * freq, len(y), rounding_mode='floor')
    prefix = torch.zeros_like(labels)
    tables = []
    for col in columns:
        prefix = (prefix << 8) + col
        tables.append(_cuda_table(prefix, labels))
    return prior, tables


@dataclass(frozen=True)
class Model:
    """Each prefix table contains sorted (context, byte) keys and biased votes.

    A positive shrink count makes each unweighted vote strictly less than
    65536. Subtracting 32768 gives a lossless signed int16 representation
    with native indexing on both backends. Restore it before weighting.
    """
    prior: object
    tables: list
    device: str

    def _cpu(self, x):
        out = np.broadcast_to(self.prior, (len(x), 256)).copy()
        prefix = np.zeros(len(x), dtype=np.int64)
        for shift, (keys, votes, _) in enumerate(self.tables):
            prefix <<= 8
            prefix += x[:, shift]
            start = np.searchsorted(keys, prefix << 8)
            lengths = np.searchsorted(keys, (prefix+1) << 8) - start
            # Expand exactly the matched runs into (query row, entry index).
            row = np.repeat(np.arange(len(x)), lengths)
            pos = np.arange(len(row)) + (start + lengths - np.cumsum(lengths))[row]
            target = keys[pos] & 255
            # Each target occurs at most once per row at a given width.
            out[row, target] += (votes[pos].astype(np.int64) + BIAS) << shift
        return out

    def _cuda(self, x):
        import torch
        columns = _tensor(x.T)
        out = self.prior.expand(len(x), -1).clone().contiguous()
        prefix = torch.zeros(len(x), dtype=torch.int64, device='cuda')
        for shift, (keys, votes, _) in enumerate(self.tables):
            prefix = (prefix << 8) + columns[shift]
            start = torch.searchsorted(keys, prefix << 8)
            lengths = torch.searchsorted(keys, (prefix+1) << 8) - start
            row = torch.repeat_interleave(lengths)
            base = start + lengths - torch.cumsum(lengths, dim=0)
            pos = torch.arange(len(row), dtype=torch.int64, device='cuda') + base.index_select(0, row)
            target = keys.index_select(0, pos) & 255
            unit = votes.index_select(0, pos).to(torch.int64) + BIAS
            out.view(-1).index_add_(0, row*256 + target, unit << shift)
        return out.cpu().numpy()

    def scores(self, x):
        """All 256 integer scores, including the prior on unseen targets."""
        _check(x)
        out = np.empty((len(x), 256), dtype=np.int64)
        evaluate = self._cuda if self.device == 'cuda' else self._cpu
        for i in range(0, len(x), BATCH):
            out[i:i+BATCH] = evaluate(x[i:i+BATCH])
        return out

    def describe(self):
        """Size and digest of a fixed little-endian layout for six ordered inputs."""
        h, size = sha256(), 0

        def emit(data):
            nonlocal size
            h.update(data)
            size += len(data)

        def array(a, fmt):
            if self.device == 'cuda':
                a = a.cpu().numpy()
            emit(a.astype(fmt, copy=False).tobytes())

        emit(struct.pack('<4I', WIDTH, 256, SCALE, SHRINK))
        array(self.prior, '<i8')
        for keys, votes, rows in self.tables:
            emit(struct.pack('<2I', rows, len(keys)))
            array(keys, '<i8')
            array(votes, '<i2')
        return dict(sha256=h.hexdigest(), parameter_bytes=size, tables=WIDTH,
                    rows=sum(t[2] for t in self.tables), entries=sum(len(t[0]) for t in self.tables),
                    alphabet=256, classes=256, columns=WIDTH)


def fit(x, y, device='cpu'):
    """Fit every prefix of six preselected bytes with the 074 integer rule."""
    _check(x)
    if not isinstance(y, np.ndarray) or y.dtype != np.uint8 or y.shape != (len(x),):
        raise ValueError('Expected one byte target for every row')
    if device not in ('cpu', 'cuda'):
        raise ValueError('Unknown device')
    prior, tables = (_cuda_fit if device == 'cuda' else _cpu_fit)(x, y)
    return Model(prior, tables, device)
