"""Paired quick check on the original 96 sites. No sampling or admission."""
import time

import numpy as np

from ..qwen177 import tapes
from ..qwen177.engine import Model, block, _linear, _norm
from ..qwen177.evidence import _chunks, _log_probs
from ..qwen177.search import _array, _energy
from ..qwen177.structure import DOWN, FINAL, READ
from ..qwen178 import fold as old
from ..qwen178.gate import Gate as Strict
from ..qwen178.layout import execute
from . import guard
from .fit import fit
from .fold import FoldPlan, schedule, store_mlp
from .gate import Gate
from .validate import validate


def _data(weight, neurons):
    rows = len(neurons)//2
    energy = _energy(weight, neurons[:rows])
    order = np.argsort(energy, kind="stable")
    return old._flat(neurons, rows), old._flat(neurons[rows:], rows), energy, order


def benchmark(job, full, starts):
    """Time a full-shaped pass and a separate worst-schedule layer fit."""
    padded = np.pad(starts, ((0, 0), (0, tapes.STEPS - 1)))
    steps = schedule(full.plan.config)
    layer_time = []

    def observe(i, w, x, y, heads, neurons):
        if i == full.plan.layers[-1]:
            begin = time.monotonic()
            a, b, energy, order = _data(w[DOWN], neurons)
            bank, _ = fit(a, w[DOWN], energy, order, [k for _, k in steps])
            validate(a, b, w[DOWN], energy, order, bank)
            layer_time.append(time.monotonic()-begin)

    start = time.monotonic()
    _, = full.forecasts([padded], tapes.START-1, tapes.STEPS, observe)
    cost, = layer_time
    seconds = time.monotonic()-start-cost
    passes = 5*len(steps) + 14 + 2*tapes.STEPS + 2*tapes.GENERATE + 10
    estimate = 1.4 * (seconds*passes + cost*len(full.plan.layers)) + 600
    job.m.update(pass_s=seconds, estimated_s=estimate, fit_layer_s=cost,
                 budgeted_traversals=passes)
    job.check()
    if estimate + job.m["elapsed_s"] > guard.LIMIT_S:
        raise TimeoutError


def _tail(plan, i, w, x, gamma, read):
    h = block(plan, i, w, x)
    y = _norm(h[:, 1:7], gamma, plan.config["rms_norm_eps"], plan.mass)
    logits = _array(_linear(y, read)).reshape(-1, read.shape[0])
    if isinstance(y, np.ndarray):
        return logits, logits
    import torch
    if read.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        raise ValueError("expected BF16 vocabulary read")
    # Same deployed states, different final multiplication only. This shadow
    # computation is diagnostic. It cannot decide any candidate's admission.
    shadow = _array(_linear(y.float(), read.float())).reshape(logits.shape)
    if not np.isfinite(shadow).all():
        raise FloatingPointError("nonfinite shadow readout")
    return logits, shadow


def _shadow(base, candidate):
    tv = np.empty(len(base))
    for s in _chunks(len(base)):
        diff = np.exp(_log_probs(base[s])) - np.exp(_log_probs(candidate[s]))
        tv[s] = .5 * np.abs(diff).sum(1)
    return dict(fp32_read_tv_mean=float(tv.mean()), fp32_read_tv_max=float(tv.max()))


def _archive(job, name, layer, arrays):
    path = job.root / name
    path.mkdir()
    guard.reserve(job.root, sum(a.nbytes for a in arrays.values()) + (1 << 20))
    digest = old._save(path / f"{layer}.npz", arrays)
    return path, dict(files=[None]*layer + [digest])


def compare(job, full, stems):
    """Cache only the final block's common input and verify a no-op replay."""
    cfg = full.plan.config
    layer = full.plan.layers[-1]
    cache = {}

    def observe(i, w, x, y, heads, neurons):
        if i == layer:
            cache.update(x=x, w=w, data=_data(w[DOWN], neurons))

    stream = full.forecasts(tapes.layouts(stems), 1, 6, observe)
    base = next(stream)
    gate = Gate(base, stream)
    w, x = cache["w"], cache["x"]
    gamma = full.src.get(FINAL, full.device)
    read = full.src.get(READ, full.device)
    repeated, shadow = _tail(full.plan, layer, w, x, gamma, read)
    if not np.array_equal(repeated, base):
        raise ValueError("cached final block failed no-op check")
    a, b, energy, order = cache["data"]
    cuts = [k for _, k in schedule(cfg)]
    points = (1, 8)
    if not set(points).issubset(cuts):
        raise ValueError("missing first two scheduled cuts")
    old_bank = old.fit(a, w[DOWN], energy, order, cuts)
    old_arrays = {"order": order, "mlp_anchors": old_bank["anchors"]}
    old_arrays.update({f"mlp_{k}": old_bank[str(k)] for k in points})
    historical = _archive(job, "quick178", layer, old_arrays)
    bank, diag = fit(a, w[DOWN], energy, order, [*points, max(cuts)])
    transfer = validate(a, b, w[DOWN], energy, order, bank)
    arrays = {"order": order}
    store_mlp(arrays, {k: bank[k] for k in points})
    current = _archive(job, "quick179", layer, arrays)
    report = dict(layouts=gate.summary(), replay_exact=True, fit_rows=len(a),
                  confirmation_rows=len(b), spans={str(k): diag[str(k)] | transfer[str(k)]
                                                  for k in points}, trials=[])
    job.m["quick"] = report
    targets = stems[:, 2:8].ravel()
    for k in points:
        for layout in ("fold", "padded"):
            control = None
            for name, cls, files in (("delete", FoldPlan, current),
                                     ("178", old.FoldPlan, historical),
                                     ("179", FoldPlan, current)):
                mode = "delete" if name == "delete" else "fold"
                plan = cls(cfg, *files, 1, k, mode=mode)
                # Exercise actual slices and the same transient zero restoration.
                compact = Model(full.src, plan, full.device)
                compact.resident = {str(layer): plan.layer(layer, w)}
                model = execute(compact, layout)
                (_, edited), = model.parts()
                logits, fp = _tail(plan, layer, edited, x, gamma, read)
                stats, veto = gate.audit(logits, targets)
                _, strict = Strict.audit(gate, logits, targets)
                if control is None:
                    control = logits, veto, strict
                stats.update(_shadow(shadow, fp))
                stats.update(cut=k, layout=layout, fitter=name,
                             corrected_elements=plan.changed, attempted_elements=plan.patched,
                             same_as_delete_rows=int((logits == control[0]).all(axis=1).sum()),
                             shared_delete_vetoes=int((veto & control[1]).sum()),
                             shared_strict_delete_vetoes=int((strict & control[2]).sum()),
                             confirmation_vetoes=int(veto[len(veto)//2:].sum()),
                             net_saved_bytes=full.plan.nbytes-plan.nbytes-getattr(model, "index_bytes", 0))
                report["trials"].append(stats)
                job.save()
                del edited, compact, model, fp
