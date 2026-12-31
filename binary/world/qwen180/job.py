"""180. Offline comparison on an already verified, immutable Qwen3 download."""
import argparse
from hashlib import sha256
from pathlib import Path
import signal
import time

import numpy as np

from ..qwen177 import source, tapes
from ..qwen177.evidence import scores
from ..qwen177.engine import Model as BFModel
from ..qwen177.structure import Plan
from .curve import series
from ..qwen179.job import _sealed, _generate, _timeout
from . import guard, contexts
from .engine import Model, execute
from .repair import ANCHORS, RIDGE
from .fold import Builder, FoldPlan, schedule, summary
from .quick import compare, benchmark, verify, _bf16
from .gate import Gate, comparison, split_metrics

DEVICE = "cuda:0"
FIRST = tapes.START - 1
CAL, HOLD = 18001, 18002


def _sample(job, full, tokenizer, split):
    private = job.private
    if split == "cal":
        stems, seed = tapes.STEMS, CAL
    elif split == "held" and private.get("curve_complete") and "frozen" in private:
        stems, seed = tapes.UNSEEN, HOLD
    else:
        raise ValueError("unsealed decision")
    start = tapes.prompts(tokenizer, stems)
    if split == "held":
        tapes.disjoint(start, np.array(private["cal"]))
        _, auxiliary, fresh = contexts.batches(tokenizer)
        tapes.disjoint(start, auxiliary)
        tapes.disjoint(start, fresh)

    def save(ids):
        private[split] = ids.tolist()
        job.m[split + "_steps"] = ids.shape[1] - tapes.START
        job.save(boundary=True)

    return tapes.sample(full, start, seed, save, private.get(split))


def _score(model, ids):
    return model.predict(ids[:, :-1], FIRST, tapes.STEPS)


def _reference(full, ids, builder=None, auxiliary=None, low=None):
    digest = sha256()

    def record(y, read):
        if not low:
            low.append(_bf16(y, read))

    def responses():
        extra = (auxiliary, builder.auxiliary) if builder is not None else None
        for x in full.forecasts(tapes.layouts(ids[:, :-1]), FIRST, tapes.STEPS, builder,
                                auxiliary=extra, observe_read=record if low is not None else None):
            digest.update(np.ascontiguousarray(x))
            yield x

    stream = responses()
    base = next(stream)
    gate = Gate(base, stream)
    return base, gate, digest.hexdigest()


def _bank(job, full, cal, steps, auxiliary):
    private, root = job.private, job.root
    builder = None
    if "index" not in private:
        if "partial" not in private:
            (root / "bank").mkdir()

        def progress(index):
            private["partial"] = index
            job.m["layers_ready"] = len(index["files"])
            job.save(boundary=True)

        builder = Builder(full.plan.config, len(cal)//2, root / "bank",
                          lambda n: guard.reserve(root, n), steps,
                          index=private.get("partial"), checkpoint=progress, confirm=True)
    base, gate, digest = _reference(full, cal, builder, auxiliary)
    if builder is not None:
        private.update(index=builder.finish(), reference_sha=digest)
        private.pop("partial")
        job.m["screens"] = summary(private["index"], steps)
    elif digest != private["reference_sha"]:
        raise ValueError("original layouts changed on resume")
    job.m["calibration"] = gate.summary()
    job.save(boundary=True)
    return base, gate


def _sweep(job, full, cal, auxiliary):
    steps = schedule(full.plan.config)
    job.stage("fit_and_layouts")
    base, gate = _bank(job, full, cal, steps, auxiliary)
    targets = cal[:, tapes.START:].ravel()
    job.stage("full_repeat")
    repeated = _score(full, cal)
    stats, failed = gate.audit(repeated, targets)
    job.m["full_repeat"] = stats
    if failed.any() or not np.array_equal(base, repeated):
        raise ValueError("identical-layout original is not reproducible")
    del base, repeated
    job.stage("calibration_curve")

    def oracle(n, k, kind, mode):
        start = time.monotonic()
        storage = {"padded": "fold", "padded_delete": "delete"}.get(mode, mode)
        plan = FoldPlan(full.plan.config, job.root / "bank", job.private["index"], n, k, kind, storage)
        trial = Model(full.src, plan, full.device, job.check)
        if mode in ("padded", "padded_delete"):
            trial = execute(trial, "padded")
        logits = _score(trial, cal)
        audit, broken = gate.audit(logits, targets)
        audit.update(split_metrics(gate._base, logits, targets))
        audit.update(confirmation_vetoes=int(broken[len(broken)//2:].sum()),
                     seconds=time.monotonic()-start, saved_bytes=full.plan.nbytes-plan.nbytes,
                     tensor_bytes=plan.nbytes, corrected_elements=plan.changed,
                     attempted_elements=plan.patched, index_bytes=getattr(trial, "index_bytes", 0),
                     net_saved_bytes=full.plan.nbytes-plan.nbytes-getattr(trial, "index_bytes", 0))
        return audit, broken

    series(job, steps, oracle)
    _conflict(job, steps)


def _conflict(job, steps):
    if "first_veto" in job.m and "conflict" not in job.m:
        j = job.m["first_veto"]
        n, k = steps[j]
        trials = [r for r in job.m["curve"] if r["kind"] == "mlp"
                  and r["role"] in ("proposal", "control")
                  and (r["suffix_layers"], r["removed_per_layer"]) == (n, k)]
        if {r["mode"] for r in trials} != {"fold", "delete", "padded", "padded_delete"}:
            raise ValueError("missing first-conflict control")
        job.m["conflict"] = dict(screen=job.m["screens"][j], comparisons=trials)
        job.save()


def _evaluate(job, full, tokenizer, held, plan):
    m = job.m
    job.stage("held_reference")
    low = []
    base, gate, _ = _reference(full, held, low=low)
    targets = held[:, tapes.START:].ravel()
    m.update(held_layouts=gate.summary(), original=scores(base, base, targets),
             held_original_read_shift=comparison(low[0], base, targets))
    del base
    job.stage("held_sealed")
    layout = job.private["layout"]
    compact = Model(full.src, plan, full.device, job.check)
    model = execute(compact, layout)
    m["index_bytes"] = getattr(model, "index_bytes", 0)
    m["net_saved_bytes"] = full.plan.nbytes-plan.nbytes-m["index_bytes"]
    pred = _score(model, held)
    m["structured"], failed = gate.audit(pred, targets)
    m["held_pass"] = not bool(failed.any())
    m["held_against_bf16_original"] = comparison(low.pop(), pred, targets)
    if job.private["frozen"] >= 0:
        job.stage("held_matched_delete")
        raw = FoldPlan(full.plan.config, job.root / "bank", job.private["index"],
                       plan.suffix, plan.cut, mode="delete")
        raw_logits = _score(execute(Model(full.src, raw, full.device, job.check), layout), held)
        m["matched_deletion"], _ = gate.audit(raw_logits, targets)
        raw_stats = m["matched_deletion"]
        m["held_repair_win"] = bool(
            plan.changed and m["held_pass"]
            and m["structured"]["tv_mean"] < raw_stats["tv_mean"]
            and m["structured"]["kl_mean_nats"] < raw_stats["kl_mean_nats"])
        m["held_corrected_elements"] = plan.changed
        del raw_logits
    # Keep the original choice fixed regardless of these answers.
    initial = tapes.prompts(tokenizer, [tapes.GENERATION])[:1]
    tapes.disjoint(initial, held)
    tapes.disjoint(initial, np.asarray(job.private["cal"]))
    job.stage("full_generation")
    expected = _generate(job, "original", full, initial)
    if full.device is not None:
        job.stage("bf16_control_generation")
        old = BFModel(full.src, full.plan, full.device, job.check)
        old_seq = _generate(job, "original_bf16", old, initial, expected)
    if plan.nbytes <= guard.EXPORT:
        import torch
        job.stage("compact_reload")
        guard.reserve(job.root, plan.nbytes + (8 << 20))
        path = job.root / "compact"
        compact.materialize(path)
        torch.cuda.empty_cache()
        compact = Model(path, plan, full.device, job.check)
        if plan.nbytes <= guard.RESIDENT:
            compact.load()
        model = execute(compact, layout)
        if not np.array_equal(pred, _score(model, held)):
            raise ValueError("compact reload changed forecast")
        m["reload_matched"] = True
    job.stage("sealed_generation")
    seq = _generate(job, "structured", model, initial, expected)
    if full.device is not None:
        m["matching_bf16_tokens"] = int((seq == old_seq).sum())
    m["fit"] = ("resident" if model.resident is not None else
                "over_card" if plan.nbytes > m["total_gpu"] else "outside_worker_budget")
    m["decoded_nonempty"] = bool(tokenizer.decode(seq[0].tolist(), skip_special_tokens=True).strip())
    m["positive_saving"] = m["net_saved_bytes"] > 0 and m["held_pass"]
    m["passed_tested_scope"] = bool(m["fit"] == "resident" and m["positive_saving"] and
                                    m.get("reload_matched") and
                                    m["decoded_nonempty"] and np.array_equal(seq, expected))


def _smoke(job, full, tokenizer):
    from .test_torch import parity as check_writes
    from .test_engine import parity as check_read
    job.stage("gpu_parity")
    check_read(DEVICE)
    check_writes(DEVICE)
    job.stage("quick_references")
    familiar, auxiliary, fresh = contexts.batches(tokenizer)
    compare(job, full, familiar, auxiliary, fresh)
    job.stage("time_projection")
    benchmark(job, full, tapes.prompts(tokenizer, tapes.STEMS), auxiliary)
    job.save()


def _run(job):
    job.enable_pause()
    import torch
    from transformers import AutoTokenizer
    job.stage("source_verify")
    src = source.Source(guard.SOURCE, job.check)
    tokenizer = AutoTokenizer.from_pretrained(str(src.path), local_files_only=True,
                                               trust_remote_code=False)
    job.start_cuda()
    full = Model(src, Plan(src.config), DEVICE, job.check)
    if full.plan.nbytes != source.TENSOR_BYTES:
        raise ValueError("wrong original size")
    job.m.update(readout="tiled_fp32", support_starts=len(contexts.SUPPORT),
                 screen_starts=len(contexts.SCREEN), fresh_starts=len(contexts.FRESH),
                 original_bytes=full.plan.nbytes, seeds=[CAL, HOLD], steps=tapes.STEPS,
                 prompt_tokens=tapes.START, draws=tapes.DRAWS, anchors=ANCHORS, ridge=RIDGE,
                 disk_limit=source.LIMIT, host_limit=guard.HOST, allocator_limit=guard.GPU,
                 resident_limit=guard.RESIDENT, time_limit=guard.LIMIT_S)
    with torch.inference_mode():
        if job.quick:
            _smoke(job, full, tokenizer)
            torch.cuda.synchronize()
            job.check()
            return
        verify(job.m["quick"], full.plan.config)
        if not job.before or (not job.private.get("cal") and
                              job.m["estimated_s"] > guard.remaining(job)):
            raise TimeoutError
        if not job.private.get("curve_complete"):
            job.stage("calibration_sampling")
            cal = _sample(job, full, tokenizer, "cal")
            _, auxiliary, _ = contexts.batches(tokenizer)
            _sweep(job, full, cal, auxiliary)
        _conflict(job, schedule(src.config))
        plan = _sealed(job.root, src.config, job.private)
        job.m.update(saved_bytes=full.plan.nbytes-plan.nbytes, sealed_bytes=plan.nbytes)
        job.stage("held_sampling")
        held = _sample(job, full, tokenizer, "held")
        _evaluate(job, full, tokenizer, held, plan)
    torch.cuda.synchronize()
    job.check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--quick", action="store_true")
    phase.add_argument("--owner-approved", action="store_true")
    parser.add_argument("--continue", dest="resume", action="store_true")
    args = parser.parse_args()
    guard.preflight(args.pin, args.out)
    job = guard.Job(args.out, args.pin, args.resume, args.quick)
    try:
        signal.signal(signal.SIGALRM, _timeout)
        limit = guard.QUICK_S if args.quick else guard.LIMIT_S - job.m["prior_s"]
        signal.setitimer(signal.ITIMER_REAL, max(.001, limit-job.before-(time.monotonic()-job.start)))
        _run(job)
        job.save("checked" if args.quick else "complete")
    except guard.Pause:
        return 2
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        job.m["failure"] = type(exc).__name__
        job.save("time_stop" if isinstance(exc, TimeoutError) else "failed")
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        job.close()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        print("180 stopped:", type(exc).__name__)
        code = 1
    raise SystemExit(code)
