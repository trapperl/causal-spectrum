"""070–072. One categorical update rule for every task, with independent NumPy and CUDA paths."""
from dataclasses import dataclass
from hashlib import sha256
from operator import index
import struct

import numpy as np


SCALE = 65536
SHRINK = 2
MAX_SHIFT = 10
BATCH = 65536


def _check(x, width, alphabet):
    if (not isinstance(x, np.ndarray) or x.ndim != 2 or x.dtype.kind not in 'iu'
            or x.shape[1] != width or not 0 < len(x) <= 2**24
            or x.min() < 0 or x.max() >= alphabet):
        raise ValueError('Expected nonempty integer rows in the input alphabet')


def _spec(x, y, groups, alphabet, classes):
    if (type(alphabet) is not int or type(classes) is not int
            or not 2 <= alphabet <= 256 or not 2 <= classes <= 256
            or not isinstance(x, np.ndarray) or x.ndim != 2 or not 0 < x.shape[1] <= 65535):
        raise ValueError('Invalid alphabet, classes or dimensions')
    width = x.shape[1]
    _check(x, width, alphabet)
    if (not isinstance(y, np.ndarray) or y.shape != (len(x),) or y.dtype.kind not in 'iu'
            or y.min() < 0 or y.max() >= classes):
        raise ValueError('One in-range integer target required per row')
    groups = tuple(tuple(index(i) for i in g) for g in groups)
    if not 1 <= len(groups) <= 4096 or len(set(groups)) != len(groups):
        raise ValueError('Expected distinct context groups')
    for group in groups:
        if (not 1 <= len(group) <= 60 or alphabet**len(group) > 1 << 60
                or min(group) < 0 or max(group) >= width or len(group) != len(set(group))):
            raise ValueError('Invalid context or packed address over 60 bits')
    return width, groups


def _packed(x, group, alphabet):
    # Mixed radix, with the first column most significant. No key collisions.
    key = x[:, group[0]].astype(np.int64)
    for i in group[1:]:
        key *= alphabet
        key += x[:, i].astype(np.int64, copy=False)
    return key


def _cpu_fit(x, y, groups, alphabet, classes):
    y = y.astype(np.int64, copy=False)
    prior = 1 + SCALE * np.bincount(y, minlength=classes).astype(np.int64, copy=False) // len(y)
    tables = []
    for group in groups:
        keys, row = np.unique(_packed(x, group, alphabet), return_inverse=True)
        counts = np.bincount(row*classes + y, minlength=len(keys)*classes).reshape(-1, classes)
        counts = counts.astype(np.int64, copy=False)
        unit = SCALE * counts // (counts.sum(1, keepdims=True) + SHRINK)
        votes = unit << min(len(group)-1, MAX_SHIFT)
        tables.append((keys, votes.astype(np.int32)))
    return prior, tables


def _cuda_key(x, group, alphabet):
    key = x[:, group[0]].contiguous().clone()
    for i in group[1:]:
        key.mul_(alphabet).add_(x[:, i])
    return key


def _tensor(x):
    import torch
    return torch.from_numpy(x.astype(np.int64, order='C', copy=True)).to('cuda')


def _cuda_fit(x, y, groups, alphabet, classes):
    import torch
    x, y = _tensor(x), _tensor(y)
    ones = torch.ones_like(y)
    prior = torch.zeros(classes, dtype=torch.int64, device='cuda')
    prior.scatter_add_(0, y, ones)
    prior = 1 + torch.div(prior*SCALE, len(y), rounding_mode='floor')
    tables = []
    for group in groups:
        key = _cuda_key(x, group, alphabet)
        keys, row = torch.unique(key, sorted=True, return_inverse=True)
        counts = torch.zeros(len(keys)*classes, dtype=torch.int64, device='cuda')
        counts.scatter_add_(0, row*classes + y, ones)
        counts = counts.view(-1, classes)
        support = counts.sum(dim=1, keepdim=True)
        unit = torch.div(counts*SCALE, support+SHRINK, rounding_mode='floor')
        votes = unit * (1 << min(len(group)-1, MAX_SHIFT))
        tables.append((keys, votes.to(torch.int32)))
    return prior, tables


@dataclass(frozen=True)
class Model:
    width: int
    groups: tuple
    alphabet: int
    classes: int
    prior: object
    tables: list
    device: str

    def _cpu(self, x):
        out = np.broadcast_to(self.prior, (len(x), self.classes)).copy()
        for group, (keys, votes) in zip(self.groups, self.tables, strict=True):
            key = _packed(x, group, self.alphabet)
            row = np.minimum(np.searchsorted(keys, key), len(keys)-1)
            out += votes[row] * (keys[row] == key)[:, None]
        return out

    def _cuda(self, x):
        import torch
        x = _tensor(x)
        out = self.prior.expand(len(x), -1).clone()
        for group, (keys, votes) in zip(self.groups, self.tables, strict=True):
            key = _cuda_key(x, group, self.alphabet)
            row = torch.searchsorted(keys, key).clamp_max_(len(keys)-1)
            hit = keys.index_select(0, row).eq(key)
            out.add_(votes.index_select(0, row) * hit[:, None])
        return out.cpu().numpy()

    def scores(self, x):
        _check(x, self.width, self.alphabet)
        result = np.empty((len(x), self.classes), dtype=np.int64)
        evaluate = self._cuda if self.device == 'cuda' else self._cpu
        for start in range(0, len(x), BATCH):
            result[start:start+BATCH] = evaluate(x[start:start+BATCH])
        return result

    def describe(self):
        """Hash and size a common little-endian deployment layout, omitting runtime overhead."""
        h, size = sha256(), 0

        def emit(data):
            nonlocal size
            h.update(data)
            size += len(data)

        def array(a, fmt):
            if self.device == 'cuda':
                a = a.cpu().numpy()
            emit(a.astype(fmt, copy=False).tobytes())

        emit(struct.pack('<4I', self.width, self.alphabet, self.classes, len(self.groups)))
        array(self.prior, '<i8')
        for g, (keys, votes) in zip(self.groups, self.tables, strict=True):
            emit(struct.pack('<2I', len(g), len(keys)))
            emit(struct.pack('<%dH' % len(g), *g))
            array(keys, '<i8')
            array(votes, '<i4')
        return dict(sha256=h.hexdigest(), parameter_bytes=size, tables=len(self.groups),
                    rows=sum(len(k) for k, _ in self.tables), alphabet=self.alphabet,
                    classes=self.classes, columns=self.width)


def fit(x, y, groups, alphabet, classes, *, device='cpu'):
    """The only training interface. No task, motion law, test inputs or seed is supplied."""
    width, groups = _spec(x, y, groups, alphabet, classes)
    if device not in ('cpu', 'cuda'):
        raise ValueError('Unknown device')
    build = _cuda_fit if device == 'cuda' else _cpu_fit
    prior, tables = build(x, y, groups, alphabet, classes)
    return Model(width, groups, alphabet, classes, prior, tables, device)
