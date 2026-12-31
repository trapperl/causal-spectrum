"""Eliminate columns by projection onto a shared-context dictionary.

Fit once to the discovery histories, in original coordinates. Never refit
on a trial's forecast, counterexample, confirmation or evaluation history.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..qwen177.search import _array, _energy
from ..qwen177.structure import DOWN, O, Edit, Plan, take

ANCHORS = 64
RIDGE = 0.01


def schedule(config):
    """Expand the affected suffix, then increase its common cut in nested steps."""
    layers, m = config["num_hidden_layers"], config["intermediate_size"]
    first = [(1, k) for k in (1, 8, 32, 128, 512, 1024)]
    suffix = [(n, 1024) for n in (4, 16)]
    broad = [(layers, k) for k in (*range(1024, 23553, 1024), 24064)]
    return [(n, k) for n, k in first + suffix + broad if n <= layers and k < m]


def representatives(x, removed, survivors, energy, count):
    """Rank retained channels by incoming mass from removed rows of W.

    M is [positive activation, negative magnitude] by discovery site.
    Form u W by two matrix-vector products. No channel-square matrix.
    """
    m = np.concatenate((x.clip(min=0), (-x).clip(min=0)), axis=0)
    row_mass = m.sum(0, dtype=np.float64)
    col_mass = m.sum(1, dtype=np.float64)
    u = np.zeros(len(row_mass))
    u[removed] = np.sqrt(energy[removed])
    u = np.divide(u, row_mass, out=np.zeros_like(u), where=row_mass > 0)
    context = m @ u
    context = np.divide(context, col_mass, out=np.zeros_like(context), where=col_mass > 0)
    incoming = context @ m[:, survivors]
    order = np.lexsort((survivors, -energy[survivors], -incoming))
    return survivors[order[:count]]


def projector(x, anchors, ridge=RIDGE):
    """Return a linear map from site targets to coefficients on retained units."""
    z = x[:, anchors].astype(np.float64)
    norms = np.linalg.norm(z, axis=0)
    norms[norms == 0] = 1.
    z /= norms
    if ridge == 0:
        return np.linalg.pinv(z) / norms[:, None]
    gram = z.T @ z
    gram.flat[::len(anchors)+1] += ridge
    return np.linalg.solve(gram, z.T) / norms[:, None]


def _proportional(x, ids, removed, coefs):
    """Avoid ridge bias if a survivor exactly reproduces a discovery column.

    A normalized inner product only nominates a pair. Check the signed
    multiple at every observed site before replacing its fitted coefficients.
    """
    z = x[:, ids].astype(np.float64)
    norms = np.linalg.norm(z, axis=0)
    basis = z / np.where(norms > 0, norms, 1.)
    for start in range(0, len(removed), 1024):
        y = x[:, removed[start:start+1024]].astype(np.float64)
        length = np.linalg.norm(y, axis=0)
        corr = np.abs(basis.T @ y)
        best = corr.argmax(axis=0)
        for j in np.flatnonzero((length > 0) & (corr.max(axis=0) >= .999999 * length)):
            col = z[:, best[j]]
            pivot = np.abs(col).argmax()
            ratio = np.float32(y[pivot, j] / col[pivot])
            if np.isfinite(ratio) and np.array_equal(y[:, j], col * float(ratio)):
                coefs[:, start+j] = 0
                coefs[best[j], start+j] = ratio


def _multiply(weight, ids, coefs):
    # Slice on the device. Only the compact projection crosses back to RAM.
    w = take(weight, 1, ids)
    if isinstance(w, np.ndarray):
        return w.astype(np.float32) @ coefs.T
    import torch
    return _array(w.float() @ torch.as_tensor(coefs.T, device=w.device))


def fit(x, weight, energy, order, cuts, count=ANCHORS, ridge=RIDGE):
    """Nested output corrections in one sweep. Each removed column is read once.

    For each cut D, write B'_S = B_S + B_D (P X_D)^T. Here S is a small
    subset of survivors fixed across the nested cuts. B has output rows.
    """
    if (not cuts or x.ndim != 2 or not len(x) or min(cuts) < 1 or max(cuts) >= len(order)
            or len(energy) != len(order) or weight.shape[1] != len(order)
            or x.shape[1] != len(order) or count < 1 or ridge < 0
            or not np.isfinite(x).all() or not np.isfinite(energy).all()
            or not np.isfinite(ridge) or np.any(energy < 0)
            or not np.array_equal(np.sort(order), np.arange(len(order)))):
        raise ValueError("invalid calibration or fold sizes")
    removed, survivors = order[:max(cuts)], order[max(cuts):]
    ids = representatives(x, removed, survivors, energy, count)
    solve = projector(x, ids, ridge)
    coefs = (solve @ x[:, removed]).astype(np.float32)
    _proportional(x, ids, removed, coefs)
    current = _array(take(weight, 1, ids)).astype(np.float32, copy=True)
    result = {"anchors": ids}
    start = 0
    for stop in sorted(set(cuts)):
        current += _multiply(weight, removed[start:stop], coefs[:, start:stop])
        if not np.isfinite(current).all():
            raise FloatingPointError("nonfinite folded read")
        result[str(stop)] = current.copy()
        start = stop
    return result


def _flat(acts, rows):
    return _array(acts[:rows]).reshape(-1, acts.shape[-1])


def _save(path, arrays):
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return sha256(path.read_bytes()).hexdigest()


class Builder:
    """Observer attached to the unpadded original traversal only."""

    def __init__(self, config, rows, directory, reserve, steps=None):
        self.plan = Plan(config)
        self.steps = schedule(config) if steps is None else steps
        self.rows = rows
        self.directory = Path(directory)
        self.reserve = reserve
        self.index = {"files": [], "probes": {}}

    def __call__(self, i, w, x, y, heads, neurons):
        p = self.plan
        if i != len(self.index["files"]) or self.rows > len(x):
            raise ValueError("unordered discovery tape")
        cuts = [k for n, k in self.steps if i >= len(p.layers)-n]
        energy = _energy(w[DOWN], neurons[:self.rows])
        order = np.argsort(energy, kind="stable")
        arrays = {"order": order}
        if cuts:
            mlp = fit(_flat(neurons, self.rows), w[DOWN], energy, order, cuts)
            arrays.update({"mlp_" + k: v for k, v in mlp.items()})

        # A separate global minimum mirrors the early-layer ranking of 177.
        best = self.index["probes"].get("single")
        if best is None or float(energy[order[0]]) < best["energy"]:
            self.index["probes"]["single"] = dict(layer=i, energy=float(energy[order[0]]))
            first = fit(_flat(neurons, self.rows), w[DOWN], energy, order, [1])
            arrays["single_anchors"] = first["anchors"]
            arrays["single_read"] = first["1"]

        # Independent single-structure probes, never links in the MLP chain.
        he = _energy(w[O], heads[:self.rows])
        for kind, width in (("head", p.d), ("kv", p.d*p.group)):
            if len(he) == width:
                continue
            by_unit = he.reshape(-1, width).sum(1)
            j = int(by_unit.argmin())
            best = self.index["probes"].get(kind)
            if best is None or float(by_unit[j]) < best["energy"]:
                self.index["probes"][kind] = dict(layer=i, drop=j, energy=float(by_unit[j]))
                order = np.roll(np.arange(len(he)), -j*width)
                result = fit(_flat(heads, self.rows), w[O], he, order, [width])
                arrays[kind + "_anchors"] = result["anchors"]
                arrays[kind + "_read"] = result[str(width)]
        self.reserve(sum(v.nbytes for v in arrays.values()) + (1 << 20))
        digest = _save(self.directory / f"{i}.npz", arrays)
        self.index["files"].append(digest)

    def finish(self):
        if len(self.index["files"]) != len(self.plan.layers):
            raise ValueError("incomplete fold bank")
        return self.index


class FoldPlan(Plan):
    """A reproducible recipe for a physical BF16 slice or same-width diagnostic."""

    def __init__(self, config, directory, index, suffix, cut, kind="mlp", mode="fold"):
        if mode not in ("fold", "delete", "mask", "wide_fold"):
            raise ValueError("unknown control")
        self.kind, self.mode = kind, mode
        self.directory, self.index = Path(directory), index
        self.cut, self.suffix = cut, suffix
        self.wide = mode in ("mask", "wide_fold")
        self.correct = mode in ("fold", "wide_fold")
        self.probe = None
        self.changed = self.patched = 0
        if kind == "mlp":
            if not (0 < suffix <= config["num_hidden_layers"] and 0 < cut < config["intermediate_size"]):
                raise ValueError("bad suffix or cut")
        elif kind == "single" and (suffix, cut) == (0, 0):
            self.single_layer = index["probes"]["single"]["layer"]
            suffix = cut = 1
        elif kind in ("head", "kv") and (suffix, cut) == (0, 0):
            best = index["probes"][kind]
            self.probe = Edit(kind, best["layer"], best["drop"])
        else:
            raise ValueError("unsupported structure")
        super().__init__(config, [self.probe] if self.probe and not self.wide else [])
        if len(index["files"]) != len(self.layers):
            raise ValueError("bad bank length")
        if not self.wide:
            self.nbytes -= 6 * self.width * suffix * cut

    def _read_bank(self, i):
        path = self.directory / f"{i}.npz"
        if sha256(path.read_bytes()).hexdigest() != self.index["files"][i]:
            raise ValueError("changed fold bank")
        return np.load(path, allow_pickle=False)

    def layer(self, i, w):
        if self.probe:
            if i != self.probe.layer:
                return w
        elif self.kind == "single":
            if i != self.single_layer:
                return w
        elif i < len(self.layers) - self.suffix:
            return w
        with self._read_bank(i) as bank:
            if self.probe:
                key = O
                width = self.d * (self.group if self.kind == "kv" else 1)
                start = self.probe.drop * width
                dropped = np.arange(start, start + width)
                read = self.kind + "_read"
            else:
                key = DOWN
                if self.kind == "single":
                    dropped = bank["order"][:1]
                    read = "single_read"
                else:
                    dropped = bank["order"][:self.cut]
                    read = "mlp_" + str(self.cut)
            survivors = np.delete(np.arange(w[key].shape[1]), dropped)
            if self.wide:
                out = dict(w)
                out[key] = take(w[key], 1, np.arange(w[key].shape[1]))
                out[key][:, dropped.tolist()] = 0
            elif self.probe:
                out = super().layer(i, w)
            else:
                self.slices[i] = (None, None, survivors)
                out = super().layer(i, w)
                self.slices[i] = (None, None, None)
            if self.correct:
                ids = bank[self.kind + "_anchors"]
                dest = np.searchsorted(survivors, ids)
                if not np.array_equal(survivors[dest], ids):
                    raise ValueError("fold involved a removed anchor")
                cols = ids if self.wide else dest
                correction = bank[read]
                if not isinstance(out[key], np.ndarray):
                    import torch
                    correction = torch.as_tensor(correction, device=out[key].device, dtype=out[key].dtype)
                before = take(out[key], 1, cols)
                self.patched += int(np.prod(before.shape))
                self.changed += int((before != correction).sum())
                out[key][:, cols.tolist()] = correction
            return out
