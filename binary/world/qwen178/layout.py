"""Execute compact storage at original GEMM widths, one transient layer at a time."""
import numpy as np

from ..qwen177.engine import Model
from ..qwen177.structure import DOWN, GATE, UP


class Padded(Model):
    """The only persistent weights are in compact. Zero slots are never saved."""

    def __init__(self, compact):
        p = compact.plan
        if p.kind != "mlp" or p.wide:
            raise ValueError("padding requires compact MLP weights")
        super().__init__(compact.src, p, compact.device, compact.check)
        self.compact = compact
        self.resident = compact.resident
        self.positions = {}
        self.index_bytes = 0
        for i in p.layers[-p.suffix:]:
            with p._read_bank(i) as bank:
                mask = np.ones(p.m, dtype=bool)
                mask[bank["order"][:p.cut]] = False
            packed = np.packbits(mask)
            self.positions[str(i)] = packed
            self.index_bytes += packed.nbytes

    def parts(self):
        for key, w in self.compact.parts():
            if key not in self.positions:
                yield key, w
                continue
            ids = np.flatnonzero(np.unpackbits(self.positions[key], count=self.plan.m))
            out = dict(w)
            for name, axis in ((GATE, 0), (UP, 0), (DOWN, 1)):
                a = w[name]
                shape = list(a.shape)
                shape[axis] = self.plan.m
                if isinstance(a, np.ndarray):
                    z = np.zeros(shape, dtype=a.dtype)
                    if axis:
                        z[:, ids] = a
                    else:
                        z[ids] = a
                else:
                    import torch
                    z = a.new_zeros(shape)
                    z.index_copy_(axis, torch.as_tensor(ids, device=a.device), a)
                out[name] = z
                del z, a
            yield key, out
            del out, w

    def load(self, rounded=False):
        raise ValueError("load compact weights before wrapping")

    def materialize(self, path):
        raise ValueError("export only compact weights")


def execute(compact, mode):
    if mode == "padded":
        return Padded(compact)
    if mode != "fold":
        raise ValueError("unknown execution layout")
    return compact
