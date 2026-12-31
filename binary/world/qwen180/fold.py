"""Pair each original discovery layer with an independent auxiliary batch."""
from hashlib import sha256

import numpy as np

from ..qwen177.search import _energy
from ..qwen177.structure import DOWN, O
from ..qwen178.fold import _flat, _save, schedule
from ..qwen179.fold import Builder as Journal, FoldPlan, store_mlp
from .repair import fit, split_auxiliary


class Builder(Journal):
    """The confirmation half is used for a post-selection diagnostic only."""

    pending = None

    def auxiliary(self, i, w, x, y, heads, neurons):
        if i != self.cursor or self.pending is not None:
            raise ValueError("unordered auxiliary tape")
        self.pending = heads, neurons

    def __call__(self, i, w, x, y, heads, neurons):
        p = self.plan
        if (i != self.cursor or self.pending is None or not 0 < self.rows <= len(x)
                or self.confirm and self.rows == len(x)):
            raise ValueError("unpaired discovery tape")
        aux_heads, aux_neurons = self.pending
        self.pending = None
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
            extra = split_auxiliary(aux_neurons)
            other = _flat(neurons[self.rows:], len(neurons)-self.rows) if self.confirm else None
            bank, diagnostics = fit(activations, w[DOWN], energy, order,
                                    cuts + ([1] if new_best else []), extra, confirmation=other)
            if new_best:
                self.index["probes"]["single"] = dict(layer=i, energy=float(energy[order[0]]))
                arrays["single_anchors"], arrays["single_read"] = bank[1]
                if 1 not in cuts:
                    del bank[1], diagnostics["1"]
            store_mlp(arrays, bank)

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
                probe, _ = fit(_flat(heads, self.rows), w[O], he, order, [width],
                               split_auxiliary(aux_heads))
                arrays[kind + "_anchors"], arrays[kind + "_read"] = probe[width]
        self.reserve(sum(v.nbytes for v in arrays.values()) + (1 << 20))
        self.index["files"].append(_save(path, arrays))
        self.index["diagnostics"].append(diagnostics)
        if self.checkpoint is not None:
            self.checkpoint(self.index)


def summary(index, steps):
    rows = []
    for n, k in steps:
        layers = [d[str(k)] for d in index["diagnostics"][-n:]]
        if len(layers) != n or any(r["worse_groups"] for r in layers):
            raise ValueError("missing layer or failed group test")
        row = dict(suffix_layers=n, removed_per_layer=k)
        for name in ("exact_donors", "exact_partners", "silent_donors", "fallback"):
            row[name] = sum(d[name] for d in layers)
        for name in sorted(layers[0].keys() - row.keys()):
            values = [s[name] for s in layers if s[name] is not None]
            row[name + "_mean"] = sum(values)/len(values) if values else None
            row[name + "_max"] = max(values, default=None)
        if "transfer_error" in layers[0]:
            row["transfer_better"] = sum(s["transfer_error"] is not None and
                                         s["transfer_error"] < 1 for s in layers)
            row["transfer_worse"] = sum(s["transfer_error"] is not None and
                                        s["transfer_error"] > 1 for s in layers)
            row["zero_targets"] = sum(s["transfer_error"] is None for s in layers)
        rows.append(row)
    return rows
