"""Measure the leading W pair on the unaltered 177 stem inputs, never fold it."""
import numpy as np

from ..qwen177.discover import contrasts
from ..qwen177.search import _array
from ..qwen177.structure import PRE, POST


class PairAudit:
    def __init__(self, plan, rows):
        self.rows = rows
        self.plan = plan
        self.profiles, self.signs = [], []
        self.writes, self.gamma = [], []

    def __call__(self, i, w, x, y, heads, neurons):
        a = _array(y[:self.rows])
        self.writes.append(a)
        self.gamma.extend([_array(w[PRE]), _array(w[POST])])
        if i % 8 == 7 or i == self.plan.layers[-1]:
            self.profiles.extend((a.clip(min=0).mean(1), (-a).clip(min=0).mean(1)))
            self.signs.append(a.reshape(-1, self.plan.width) > 0)

    @staticmethod
    def _compare(a, b):
        scale = float(np.linalg.norm(b))
        return dict(rms_ratio=float(np.linalg.norm(a) / scale) if scale else None,
                    difference_over_keep=float(np.linalg.norm(a-b) / scale) if scale else None,
                    sign_agreement=float(((a > 0) == (b > 0)).mean()))

    def summary(self):
        if len(self.writes) != len(self.plan.layers):
            raise ValueError("incomplete residual check")
        pairs = contrasts(np.concatenate(self.profiles).T, np.concatenate(self.signs))
        if not pairs:
            return dict(candidates=0)
        j, k = pairs[0]
        a = np.stack([v[..., [j, k]] for v in self.writes]).astype(np.float64)
        gamma = np.stack(self.gamma).astype(np.float64)
        early = self._compare(a[0, ..., 0], a[0, ..., 1])
        total = self._compare(a[..., 0], a[..., 1])
        scales = self._compare(gamma[:, j], gamma[:, k])
        return dict(candidates=len(pairs), first_layer=early, all_layers=total,
                    norm_weights=scales)
