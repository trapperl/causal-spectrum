"""Paired final-layer and whole-model checks before any overnight decision."""
import time

import numpy as np

from ..qwen177 import tapes
from ..qwen177.engine import Model as BFModel, block, _linear, _norm
from ..qwen177.search import _array
from ..qwen177.structure import DOWN, FINAL, READ
from ..qwen179.fit import fit as legacy
from ..qwen179.gate import Gate as BFGate
from ..qwen178.fold import _save
from ..qwen179.quick import _data
from ..qwen179.fold import store_mlp
from . import guard
from .engine import Model, execute, readout
from .fold import Builder, FoldPlan, schedule, summary
from .gate import Gate, comparison, split_metrics
from .repair import fit, split_auxiliary

SETS = ("familiar", "fresh")


def steps_for(config):
    """Test the target payload itself, with no claim of GPU residency."""
    n = config["num_hidden_layers"]
    m = config["intermediate_size"]
    local = [(1, k) for k in (1, 8, 128, 1024) if k < m]
    broad = [(n, k) for k in (1024, 24064) if k < m]
    if not broad:
        broad = [(n, local[-1][1])]
    return local, broad


def benchmark(job, full, starts, auxiliary):
    """Matched traversal timing and one independent full-shaped fitting sample."""
    padded = np.pad(starts, ((0, 0), (0, tapes.STEPS - 1)))
    steps = schedule(full.plan.config)
    for key, model in (("bf16_pass_s", BFModel(full.src, full.plan, full.device, job.check)),
                       ("pass_s", full)):
        start = time.monotonic()
        model.predict(padded, tapes.START-1, tapes.STEPS)
        job.m[key] = time.monotonic()-start
        job.check()

    durations = []
    extra = []

    def support(i, w, x, y, heads, neurons):
        if i == full.plan.layers[-1]:
            extra.append(neurons)

    def observe(i, w, x, y, heads, neurons):
        if i == full.plan.layers[-1]:
            begin = time.monotonic()
            a, b, energy, order = _data(w[DOWN], neurons)
            fit(a, w[DOWN], energy, order, [k for _, k in steps],
                split_auxiliary(extra.pop()), confirmation=b)
            durations.append(time.monotonic()-begin)

    # The neutral zero suffix is used for timing only. No fit is saved.
    tuple(full.forecasts([padded], observe=observe, auxiliary=(auxiliary, support)))
    cost, = durations
    passes = 5*len(steps) + 14 + 2*tapes.STEPS + 3*tapes.GENERATE + 10
    estimate = 1.4 * (job.m["pass_s"]*passes + cost*len(full.plan.layers)) + 600
    job.m.update(estimated_s=estimate, fit_layer_s=cost, budgeted_traversals=passes)
    job.check()
    if estimate > guard.remaining(job):
        raise TimeoutError


def _bf16(y, weight):
    """Same hidden states. Only the final product changes for this control."""
    raw = _array(_linear(y, weight)).reshape(-1, weight.shape[0])
    if isinstance(y, np.ndarray):
        # Emulate final BF16 conversion for NumPy integration fixtures only.
        bits = raw.astype(np.float32).view(np.uint32)
        return ((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000).view(np.float32)
    import torch
    if weight.dtype != torch.bfloat16 or y.dtype != torch.bfloat16:
        raise ValueError("expected BF16 weights and normalized states")
    return raw


def _tail(plan, layer, w, x, gamma, read):
    states = block(plan, layer, w, x)
    y = _norm(states[:, 1:7], gamma, plan.config["rms_norm_eps"], plan.mass)
    return readout(y, read), _bf16(y, read)


def _archive(job, name, layer, arrays):
    path = job.root / name
    path.mkdir()
    guard.reserve(job.root, sum(v.nbytes for v in arrays.values()) + (1 << 20))
    digest = _save(path / f"{layer}.npz", arrays)
    return path, dict(files=[None]*layer + [digest])


def _reference(full, ids, observer, auxiliary):
    side = []
    stream = full.forecasts(tapes.layouts(ids), 1, 6, observer, auxiliary=auxiliary,
                            observe_read=lambda y, w: side.append(_bf16(y, w)))
    base = next(stream)
    fp_gate = Gate(base, stream)
    bf_gate = BFGate(side[0], iter(side[1:]))
    return fp_gate, bf_gate


def _trial(gates, pair, labels, plan, full, model, name, layout, sample, control):
    fp, bf = pair
    gate, bf_gate = gates
    stats, mask = gate.audit(fp, labels)
    if sample == "familiar":
        stats.update(split_metrics(gate._base, fp, labels))
        stats["confirmation_vetoes"] = int(mask[len(mask)//2:].sum())
    old, prior_mask = bf_gate.audit(bf, labels)
    stats["bf16"] = old
    stats["only_bf16_vetoes"] = int((prior_mask & ~mask).sum())
    stats["only_fp32_vetoes"] = int((mask & ~prior_mask).sum())
    stats["against_bf16_original"] = comparison(bf_gate._base, fp, labels)
    stats.update(sample=sample, suffix_layers=plan.suffix, cut=plan.cut,
                 layout=layout, fitter=name, corrected_elements=plan.changed,
                 attempted_elements=plan.patched, tensor_bytes=plan.nbytes,
                 net_saved_bytes=full.plan.nbytes-plan.nbytes-getattr(model, "index_bytes", 0))
    if control is not None:
        reference, prior_mask, prior = control
        stats.update(same_as_delete_rows=int((fp == reference).all(axis=1).sum()),
                     shared_delete_vetoes=int((mask & prior_mask).sum()),
                     gain_tv=prior["tv_mean"]-stats["tv_mean"],
                     gain_kl=prior["kl_mean_nats"]-stats["kl_mean_nats"])
        stats["repair_win"] = bool(sample == "fresh" and name == "180" and plan.changed
                                   and not mask.any() and stats["gain_tv"] > 0
                                   and stats["gain_kl"] > 0)
    return stats, mask


def compare(job, full, familiar, auxiliary, fresh):
    """Fit once, freeze, then test all three methods on independent starts."""
    cfg, root = full.plan.config, job.root
    layer = full.plan.layers[-1]
    local, broad = steps_for(cfg)
    path = root / "quick180"
    path.mkdir()
    builder = Builder(cfg, len(familiar)//2, path, lambda n: guard.reserve(root, n),
                      local+broad, confirm=True)
    cache = {}

    def observe(i, w, x, y, heads, neurons):
        builder(i, w, x, y, heads, neurons)
        if i == layer:
            cache.update(familiar=x, w=w, data=_data(w[DOWN], neurons))

    gates = {"familiar": _reference(full, familiar, observe, (auxiliary, builder.auxiliary))}
    current = (path, builder.finish())
    a, b, energy, order = cache.pop("data")
    old, _ = legacy(a, cache["w"][DOWN], energy, order, [k for _, k in local], spans=False)
    arrays = {"order": order}
    store_mlp(arrays, old)
    historical = _archive(job, "quick179", layer, arrays)
    del arrays, old, a, b

    def capture(i, w, x, y, heads, neurons):
        if i == layer:
            cache["fresh"] = x

    # No fitting code sees the fresh activations.
    gates["fresh"] = _reference(full, fresh, capture, None)
    gamma = full.src.get(FINAL, full.device)
    read = full.src.get(READ, full.device)
    for sample in SETS:
        pair = _tail(full.plan, layer, cache["w"], cache[sample], gamma, read)
        if not all(np.array_equal(z, gate._base) for z, gate in zip(pair, gates[sample])):
            raise ValueError("cached block failed no-op replay")
    report = dict(replay_exact=True, screens=summary(current[1], local+broad), trials=[])
    inputs = [familiar, fresh]
    labels = {name: ids[:, 2:8].ravel() for name, ids in zip(SETS, inputs)}
    for sample, (fp_gate, bf_gate) in gates.items():
        drift = comparison(bf_gate._base, fp_gate._base, labels[sample])
        report[sample] = dict(fp32=fp_gate.summary(), bf16=bf_gate.summary(),
                              original_read_shift=drift)
    job.m["quick"] = report
    job.save()

    def measure(n, k, cached):
        for layout in ("fold", "padded"):
            control = {}
            for name in (("delete", "179", "180") if cached else ("delete", "180")):
                files = historical if name == "179" else current
                mode = "delete" if name == "delete" else "fold"
                plan = FoldPlan(cfg, *files, n, k, mode=mode)
                compact = Model(full.src, plan, full.device, job.check)
                if cached:
                    compact.resident = {str(layer): plan.layer(layer, cache["w"])}
                model = execute(compact, layout)
                if cached:
                    (_, w), = model.parts()
                    pairs = [_tail(plan, layer, w, cache[s], gamma, read) for s in SETS]
                else:
                    side = []
                    fp = list(model.forecasts(inputs, 1, 6,
                                              observe_read=lambda y, w: side.append(_bf16(y, w))))
                    pairs = list(zip(fp, side, strict=True))
                for sample, pair in zip(SETS, pairs, strict=True):
                    row, mask = _trial(gates[sample], pair, labels[sample], plan, full, model,
                                       name, layout, sample, control.get(sample))
                    if name == "delete":
                        control[sample] = pair[0], mask, row
                    report["trials"].append(row)
                job.save()

    job.stage("first_cuts")
    for n, k in local:
        measure(n, k, True)
    del gamma, read
    cache.clear()
    job.stage("whole_model_checks")
    for n, k in broad:
        measure(n, k, False)
    report["fresh_wins"] = sum(int(r.get("repair_win", False)) for r in report["trials"])
    verify(report, cfg)


def verify(report, config):
    """Require the complete paired matrix, irrespective of which edits passed."""
    local, broad = steps_for(config)
    expected = {(n, k, mode, sample, method)
                for points, methods in ((local, ("delete", "179", "180")),
                                        (broad, ("delete", "180")))
                for n, k in points for mode in ("fold", "padded")
                for sample in SETS for method in methods}
    actual = [(r["suffix_layers"], r["cut"], r["layout"], r["sample"], r["fitter"])
              for r in report["trials"]]
    if (not report["replay_exact"] or len(actual) != len(expected) or set(actual) != expected
            or any("bf16" not in r or "against_bf16_original" not in r for r in report["trials"])):
        raise ValueError("incomplete early comparisons")
