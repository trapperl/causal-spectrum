"""Journal layer-local fits and apply the correct read for the requested cut."""
from collections import ChainMap
from contextlib import contextmanager
from hashlib import sha256

import numpy as np

from ..qwen177.search import _energy
from ..qwen177.structure import DOWN, O
from ..qwen178 import fold as old
from ..qwen178.fold import _flat, _save, schedule
from .fit import fit
from .validate import validate


def store_mlp(arrays, bank):
    for k, (ids, read) in bank.items():
        arrays[f"mlp_anchors_{k}"] = ids
        arrays[f"mlp_{k}"] = read


class Builder(old.Builder):
    """Fit only on discovery rows, once per original layer across all layouts."""

    def __init__(self, config, rows, directory, reserve, steps=None, *,
                 index=None, checkpoint=None, confirm=False):
        super().__init__(config, rows, directory, reserve, steps)
        self.cursor = 0
        self.confirm = confirm
        self.checkpoint = checkpoint
        if index is not None:
            self.index = index
        else:
            self.index["diagnostics"] = []

    def __call__(self, i, w, x, y, heads, neurons):
        p = self.plan
        if i != self.cursor or not 0 < self.rows <= len(x):
            raise ValueError("unordered discovery tape")
        self.cursor += 1
        path = self.directory / f"{i}.npz"
        if i < len(self.index["files"]):
            if sha256(path.read_bytes()).hexdigest() != self.index["files"][i]:
                raise ValueError("changed fold bank on resume")
            return
        cuts = [k for n, k in self.steps if i >= len(p.layers)-n]
        energy = _energy(w[DOWN], neurons[:self.rows])
        order = np.argsort(energy, kind="stable")
        arrays, diagnostics = {"order": order}, {}
        best = self.index["probes"].get("single")
        new_best = best is None or float(energy[order[0]]) < best["energy"]
        if cuts or new_best:
            activations = _flat(neurons, self.rows)
            if cuts:
                bank, diagnostics = fit(activations, w[DOWN], energy, order, cuts)
                store_mlp(arrays, bank)
                if self.confirm:
                    other = _flat(neurons[self.rows:], len(neurons)-self.rows)
                    transfer = validate(activations, other, w[DOWN], energy, order, bank)
                    for k, values in transfer.items():
                        diagnostics[k].update(values)
            if new_best:
                self.index["probes"]["single"] = dict(layer=i, energy=float(energy[order[0]]))
                if 1 not in cuts:
                    bank, _ = fit(activations, w[DOWN], energy, order, [1], spans=False)
                arrays["single_anchors"], arrays["single_read"] = bank[1]

        he = _energy(w[O], heads[:self.rows])
        for kind, width in (("head", p.d), ("kv", p.d*p.group)):
            if len(he) == width:
                continue
            units = he.reshape(-1, width).sum(1)
            j = int(units.argmin())
            best = self.index["probes"].get(kind)
            if best is None or float(units[j]) < best["energy"]:
                self.index["probes"][kind] = dict(layer=i, drop=j, energy=float(units[j]))
                order = np.roll(np.arange(len(he)), -j*width)
                probe, _ = fit(_flat(heads, self.rows), w[O], he, order, [width], spans=False)
                arrays[kind + "_anchors"], arrays[kind + "_read"] = probe[width]
        self.reserve(sum(v.nbytes for v in arrays.values()) + (1 << 20))
        self.index["files"].append(_save(path, arrays))
        self.index["diagnostics"].append(diagnostics)
        if self.checkpoint is not None:
            self.checkpoint(self.index)


class FoldPlan(old.FoldPlan):
    """Use the 178 physical slicing code with a cut-specific anchor key."""

    @contextmanager
    def _read_bank(self, i):
        with super()._read_bank(i) as bank:
            if self.kind == "mlp":
                yield ChainMap({"mlp_anchors": bank[f"mlp_anchors_{self.cut}"]}, bank)
            else:
                yield bank


def span_summary(index, steps):
    """Aggregate across just the suffix touched by each scheduled point."""
    rows = []
    for n, k in steps:
        layers = [a[str(k)] for a in index["diagnostics"][-n:]]
        if len(layers) != n:
            raise ValueError("incomplete span coverage")
        row = dict(suffix_layers=n, removed_per_layer=k)
        for name in ("exact_donors", "exact_partners", "silent_donors"):
            row[name] = sum(s[name] for s in layers)
        if "zero_confirm_target" in layers[0]:
            row["zero_confirm_target"] = sum(s["zero_confirm_target"] for s in layers)
        for name in sorted(layers[0].keys() - row.keys()):
            if name.startswith("transfer_") or name == "stored_transfer":
                zeros = [s[name] for s in layers if s["zero_confirm_target"]]
                if zeros:
                    row[name + "_zero_absolute_max"] = max(zeros)
                values = [s[name] for s in layers if not s["zero_confirm_target"]]
            else:
                values = [s[name] for s in layers]
            row[name + "_mean"] = sum(values) / len(values) if values else None
            row[name + "_max"] = max(values, default=None)
        rows.append(row)
    return rows
