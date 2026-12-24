"""085. Extend the exact 077 byte tables from six positions to twelve."""
from dataclasses import dataclass
from hashlib import sha256
import struct

import numpy as np

import scale_sparse as six
from shared_tables import SCALE, SHRINK, MAX_SHIFT


WIDTH = 12
BATCH = six.BATCH


def _check(x):
    if (not isinstance(x, np.ndarray) or x.dtype != np.uint8 or x.ndim != 2 or
            x.shape[1] != WIDTH or not 0 < len(x) <= 2**24):
        raise ValueError('Expected twelve history bytes per row')


def _cpu_branch(prefix, labels):
    """Return the table and the first retained entry of each training row's context."""
    keys, inverse, counts = np.unique((prefix << 8) + labels,
                                      return_counts=True, return_inverse=True)
    context = keys >> 8
    first = np.r_[0, np.flatnonzero(context[1:] != context[:-1])+1]
    runs = np.diff(np.r_[first, len(keys)])
    support = np.repeat(np.add.reduceat(counts, first), runs)
    unit = SCALE * counts // (support + SHRINK)
    keep = unit != 0
    # At least one label occurs >= support/256 times, hence always survives.
    # The number of surviving entries preceding each group is a unique address.
    address = np.cumsum(keep, dtype=np.int64)[first] - keep[first]
    parent = np.repeat(address, runs)[inverse]
    return (keys[keep], (unit[keep]-six.BIAS).astype(np.int16), len(first)), parent


def _cuda_branch(prefix, labels):
    import torch
    keys, inverse, counts = torch.unique((prefix << 8) + labels, sorted=True,
                                         return_counts=True, return_inverse=True)
    contexts, group, runs = torch.unique_consecutive(keys >> 8, return_inverse=True,
                                                     return_counts=True)
    sizes = torch.zeros_like(contexts).scatter_add_(0, group, counts)
    unit = torch.div(SCALE * counts, sizes.index_select(0, group)+SHRINK, rounding_mode='floor')
    keep = unit != 0
    first = torch.cumsum(runs, 0) - runs
    address = torch.cumsum(keep.to(torch.int64), 0).index_select(0, first)
    address -= keep.index_select(0, first).to(torch.int64)
    parent = address.index_select(0, group.index_select(0, inverse))
    return (keys[keep], (unit[keep]-six.BIAS).to(torch.int16), len(contexts)), parent


def fit(x, y, device='cpu'):
    """Fit nested prefixes. Column zero is the newest of twelve history bytes."""
    _check(x)
    if not isinstance(y, np.ndarray) or y.dtype != np.uint8 or y.shape != (len(x),):
        raise ValueError('Expected one byte target per row')
    if device == 'cuda':
        import torch
        labels = six._tensor(y)
        freq = torch.zeros(256, dtype=torch.int64, device='cuda')
        freq.scatter_add_(0, labels, torch.ones_like(labels))
        prior = 1+torch.div(SCALE*freq, len(y), rounding_mode='floor')
        leaf, branch = six._cuda_table, _cuda_branch
    elif device == 'cpu':
        labels = y.astype(np.int64)
        prior = 1+SCALE*np.bincount(labels, minlength=256)//len(labels)
        leaf, branch = six._cpu_table, _cpu_branch
    else:
        raise ValueError('Expected cpu or cuda')
    tables = []
    prefix = 0
    for depth, col in enumerate(x.T, 1):
        data = six._tensor(col) if device == 'cuda' else col.astype(np.int64)
        prefix = (prefix << 8) + data
        if depth < six.WIDTH or depth == WIDTH:
            tables.append(leaf(prefix, labels))
        else:
            table, prefix = branch(prefix, labels)
            tables.append(table)
    return Model(prior, tables, device)


@dataclass(frozen=True)
class Model:
    """Sorted sparse rows with a shared prior and an exact six-byte submodel.

    Depths 1–6 key by raw context. Deeper tables key by (parent address, new
    byte). The address is < 2**24, so even the combined target key fits 40
    bits. A miss below propagates -1, outside every table's valid key range.
    """
    prior: object
    tables: list
    device: str

    def _cpu(self, x, depth):
        out = np.broadcast_to(self.prior, (len(x), 256)).copy()
        prefix = np.zeros(len(x), dtype=np.int64)
        rows = np.arange(len(x))
        for i, (keys, votes, _) in enumerate(self.tables):
            prefix <<= 8
            prefix += x[:, i]
            start = np.searchsorted(keys, prefix << 8)
            length = np.searchsorted(keys, (prefix+1) << 8) - start
            row = np.repeat(rows, length)
            pos = np.arange(len(row)) + (start + length - np.cumsum(length))[row]
            unit = votes[pos].astype(np.int64) + six.BIAS
            out[row, keys[pos] & 255] += unit << min(i, MAX_SHIFT)
            if i+1 == six.WIDTH:
                if depth == six.WIDTH:
                    return out
                if depth is None:
                    shallow = out.copy()
            if six.WIDTH <= i+1 < WIDTH:
                prefix = np.where(length > 0, start, -1)
        return np.concatenate((shallow, out), axis=1) if depth is None else out

    def _cuda(self, x, depth):
        import torch
        columns = six._tensor(x.T)
        out = self.prior.expand(len(x), -1).clone().contiguous()
        prefix = torch.zeros(len(x), dtype=torch.int64, device='cuda')
        for i, (keys, votes, _) in enumerate(self.tables):
            prefix = (prefix << 8) + columns[i]
            start = torch.searchsorted(keys, prefix << 8)
            length = torch.searchsorted(keys, (prefix+1) << 8) - start
            row = torch.repeat_interleave(length)
            base = start + length - torch.cumsum(length, 0)
            pos = torch.arange(len(row), dtype=torch.int64, device='cuda') + base.index_select(0, row)
            unit = votes.index_select(0, pos).to(torch.int64) + six.BIAS
            target = keys.index_select(0, pos) & 255
            out.view(-1).index_add_(0, row*256+target, unit << min(i, MAX_SHIFT))
            if i+1 == six.WIDTH:
                if depth == six.WIDTH:
                    return out.cpu().numpy()
                if depth is None:
                    shallow = out.clone()
            if six.WIDTH <= i+1 < WIDTH:
                prefix = torch.where(length > 0, start, -1)
        if depth is None:
            out = torch.cat((shallow, out), dim=1)
        return out.cpu().numpy()

    def _evaluate(self, x, depth):
        _check(x)
        out = np.empty((len(x), 512 if depth is None else 256), dtype=np.int64)
        evaluate = self._cuda if self.device == 'cuda' else self._cpu
        for i in range(0, len(x), BATCH):
            out[i:i+BATCH] = evaluate(x[i:i+BATCH], depth)
        return out

    def scores(self, x):
        """Return all 256 votes at depth six followed by all 256 at depth twelve."""
        return self._evaluate(x, None)

    def predict_depth(self, x, depth):
        """Return the requested depth's 256 votes on the same twelve-column input."""
        if depth not in (six.WIDTH, WIDTH):
            raise ValueError('Depth must be six or twelve')
        return self._evaluate(x, depth)

    def describe(self):
        """Count little-endian bytes. Hash both layouts with their own width header."""
        full, short = sha256(), sha256()
        full.update(struct.pack('<4I', WIDTH, 256, SCALE, SHRINK))
        short.update(struct.pack('<4I', six.WIDTH, 256, SCALE, SHRINK))
        size = 16

        def emit(buf, depth):
            nonlocal size
            size += len(buf)
            full.update(buf)
            if depth <= six.WIDTH:
                short.update(buf)

        def array(a, fmt, depth):
            if self.device == 'cuda':
                a = a.cpu().numpy()
            emit(a.astype(fmt, copy=False).tobytes(), depth)

        array(self.prior, '<i8', 0)
        rows, entries = 0, 0
        for depth, (keys, votes, count) in enumerate(self.tables, 1):
            emit(struct.pack('<2I', count, len(keys)), depth)
            array(keys, '<i8', depth)
            array(votes, '<i2', depth)
            rows += count
            entries += len(keys)
            if depth == six.WIDTH:
                six_bytes, six_rows, six_entries = size, rows, entries
        return dict(sha256=full.hexdigest(), parameter_bytes=size, tables=WIDTH,
                    columns=WIDTH, alphabet=256, classes=512, classes_per_depth=256,
                    rows=rows, entries=entries, six_bytes=six_bytes, six_rows=six_rows,
                    six_entries=six_entries, six_sha256=short.hexdigest())
