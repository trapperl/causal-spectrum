"""One final-layer check followed by a streamed, diagnostic whole-model pair."""
import time

import numpy as np

from ..qwen177 import tapes
from ..qwen177.engine import _norm, block
from ..qwen177.evidence import scores
from ..qwen177.structure import EMBED, FINAL, READ
from ..qwen180.engine import _embed, readout
from ..qwen180.gate import Gate, comparison
from ..qwen180.quick import _bf16
from .engine import (ARMS, MODES, NAMES, PATHS, apply_layer, factor_bytes,
                     fit_layer, inputs, keep_norms)
from .shared import GROUPS, RANK, payload


def _read(plan, state, gamma, read, first):
    y = _norm(state[:, first:first+8], gamma, plan.config["rms_norm_eps"])
    return readout(y, read), _bf16(y, read)


def _same(original, replay):
    if isinstance(original, np.ndarray):
        return np.array_equal(original, replay)
    return original.equal(replay)


def _reference(job, full, discovery, prompts, first):
    """The only data retained for fitting are from the separate discovery tape."""
    cache = {}
    last = full.plan.layers[-1]

    def collect(i, w, x, y, heads, neurons):
        if i == last:
            cache["samples"] = inputs(full.plan, w, x, heads, neurons, first)

    def capture(i, w, x, y, heads, neurons):
        if i == last:
            cache.update(x=x, w=w)

    def historical(y, weight):
        if "old" not in cache:
            cache["old"] = _bf16(y, weight)

    stream = full.forecasts(tapes.layouts(prompts), first, 8, observe=capture,
                            auxiliary=(discovery, collect), observe_read=historical)
    gate = Gate(next(stream), stream)
    job.check()
    gamma = full.src.get(FINAL, full.device)
    read = full.src.get(READ, full.device)
    x, w = cache["x"], cache["w"]
    pair = _read(full.plan, block(full.plan, last, w, x), gamma, read, first)
    old = cache.pop("old")
    if not (_same(pair[0], gate._base) and _same(pair[1], old)):
        raise ValueError("cached no-op failed")
    return gate, old, cache, gamma, read


def _fit(job, w, samples, rank, i):
    record = {}
    job.m["fits"][str(i)] = record
    start = time.monotonic()
    result = fit_layer(w, samples, rank, job.check, record)
    counted = factor_bytes(result)
    expected = 2 * rank * sum(w[group[0]].shape[1] + sum(len(w[k]) for k in group)
                              for group in GROUPS)
    if counted != expected:
        raise ValueError("actual factor payload differs from planned bytes")
    record.update(bytes_per_arm=counted, seconds=time.monotonic()-start)
    return result


def _score(job, scope, gate, old, plan, states, gamma, read, first, targets):
    """No candidate result enters a fitter or a threshold."""
    if set(states) != set(PATHS):
        raise ValueError("missing paired states")
    rows = {}
    masks = {}
    for arm in ARMS:
        deployed = None
        for mode in MODES:
            job.check()
            fp, bf = _read(plan, states[arm, mode], gamma, read, first)
            row, veto = gate.audit(fp, targets)
            row["historical_read"] = comparison(old, bf, targets)
            if mode == "bf16":
                deployed = fp
            else:
                row["storage_shift"] = comparison(fp, deployed, targets)
            key = arm + "_" + mode
            rows[key] = row
            masks[key] = np.flatnonzero(veto).tolist()
            del fp, bf
    walk, svd = rows["walk_bf16"], rows["svd_bf16"]
    gain_tv = svd["tv_mean"]-walk["tv_mean"]
    gain_kl = svd["kl_mean_nats"]-walk["kl_mean_nats"]
    clear = walk["tv_vetoes"] == 0
    job.private["conflicts"][scope] = masks
    job.m[scope] = dict(rows=rows, gain_tv=gain_tv, gain_kl=gain_kl,
                        walk_clear=clear, svd_clear=svd["tv_vetoes"] == 0,
                        walk_win=bool(clear and gain_tv > 0 and gain_kl > 0),
                        diagnostic=scope == "whole")
    job.save()


def _stream(job, full, discovery, prompts, first, rank, last_paths, cache):
    """Freeze each pair on original discovery inputs before consuming test states.

    No dense weights or activations from earlier layers are needed once the
    states advance. The last factors are exactly those in the local comparison.
    """
    plan = full.plan
    last = plan.layers[-1]
    for key, w in full.parts():
        job.check()
        if key == "embed":
            support = _embed(w[EMBED], discovery)
            original = _embed(w[EMBED], prompts)
            states = {path: original for path in PATHS}
        elif key == "read":
            if job.m["streamed_layers"] != len(plan.layers):
                raise ValueError("incomplete traversal")
            return states, original, w[FINAL], w[READ]
        else:
            i = int(key)
            if i != plan.layers[job.m["streamed_layers"]]:
                raise ValueError("out-of-order traversal")
            observed = []

            def collect(layer, weights, x, y, heads, neurons):
                observed.append(inputs(plan, weights, x, heads, neurons, first))

            support = block(plan, i, w, support, collect)
            samples, = observed
            if i == last:
                if not (_same(cache["x"], original) and all(
                        _same(a, b) for a, b in zip(cache["samples"], samples, strict=True))):
                    raise ValueError("original inputs changed during streaming")
                paths = last_paths
            else:
                paths = _fit(job, w, samples, rank, i)
            del samples, observed
            norms = keep_norms(w)
            for path in PATHS:
                states[path] = apply_layer(plan, i, norms, states[path], paths[path], path[1])
            original = block(plan, i, w, original)
            del paths, norms
            job.m["streamed_layers"] += 1
            if (i+1) % 4 == 0 or i in (0, last):
                job.save()
        del w
    raise ValueError("missing final read")


def verify(job, plan, n, rank):
    m = job.m
    if (m.get("cached_replay") is not True or m.get("stream_replay") is not True
            or m["streamed_layers"] != len(plan.layers)
            or set(m["fits"]) != set(map(str, plan.layers))):
        raise ValueError("incomplete replay or layer coverage")
    total = 0
    for data in m["fits"].values():
        for name in NAMES:
            row = data[name]
            if (row["empty_rows"] or row["empty_columns"]
                    or not all(row[a]["supported"] for a in ARMS)):
                raise ValueError("unsupported group")
        total += data["bytes_per_arm"]
    if rank == RANK and total != payload(rank)[1]:
        raise ValueError("wrong factor byte total")
    for scope in ("final", "whole"):
        rows = m[scope]["rows"]
        if set(rows) != {a+"_"+p for a, p in PATHS}:
            raise ValueError("incomplete paired scores")
        for key, row in rows.items():
            mask = job.private["conflicts"][scope][key]
            if (row["prefixes"] != n or row["tv_vetoes"] != len(mask)
                    or mask != sorted(set(mask)) or any(j < 0 or j >= n for j in mask)):
                raise ValueError("incomplete forecast records")
    m["streamed_factor_bytes_per_arm"] = total


def compare(job, full, discovery, evaluation, first, rank=RANK):
    """No export, admission to another run, parameter search or resume."""
    if (discovery.ndim != 2 or evaluation.ndim != 2 or first < 0
            or discovery.shape[1] != first+16 or evaluation.shape[1] != first+9
            or len(discovery) == 0 or len(evaluation) == 0):
        raise ValueError("invalid discovery or forecast tape")
    prompts = evaluation[:, :-1]
    targets = evaluation[:, first+1:].ravel()
    plan, last = full.plan, full.plan.layers[-1]
    job.private.update(discovery=discovery.tolist(), evaluation=evaluation.tolist(), conflicts={})
    job.m.update(fits={}, streamed_layers=0, scored_sites=len(targets),
                 discovery_rows=16*len(discovery), rank=rank, resident_tested=False)
    job.stage("references")
    gate, old, cache, gamma, read = _reference(job, full, discovery, prompts, first)
    job.m.update(cached_replay=True, original_layouts=gate.summary(),
                 original=scores(gate._base, gate._base, targets),
                 original_read_shift=comparison(old, gate._base, targets))
    job.stage("final_fit")
    w = cache.pop("w")
    paths = _fit(job, w, cache["samples"], rank, last)
    original_layer = sum(2*w[k].shape[0]*w[k].shape[1] for group in GROUPS for k in group)
    per_layer = job.m["fits"][str(last)]["bytes_per_arm"]
    job.m["final_only_tensor_bytes"] = plan.nbytes - original_layer + per_layer
    job.m["projected_from_layer"] = plan.nbytes - len(plan.layers)*(original_layer-per_layer)
    if rank == RANK and job.m["projected_from_layer"] != sum(payload()):
        raise ValueError("local factor budget differs from model geometry")
    norms = keep_norms(w)
    del w
    job.stage("final_forecasts")
    states = {key: apply_layer(plan, last, norms, cache["x"], paths[key], key[1])
              for key in PATHS}
    _score(job, "final", gate, old, plan, states, gamma, read, first, targets)
    del states, gamma, read, norms
    # Even on a local veto, the full-size comparison is a diagnostic.
    job.stage("stream_pairs")
    states, original, gamma, read = _stream(job, full, discovery, prompts, first,
                                            rank, paths, cache)
    del paths, cache
    replay = _read(plan, original, gamma, read, first)
    if not (_same(replay[0], gate._base) and _same(replay[1], old)):
        raise ValueError("streamed no-op failed")
    del replay, original
    job.m["stream_replay"] = True
    job.stage("whole_forecasts")
    _score(job, "whole", gate, old, plan, states, gamma, read, first, targets)
    verify(job, plan, len(targets), rank)
