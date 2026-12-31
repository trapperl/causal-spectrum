"""178. Offline comparison on an already verified, immutable Qwen3 download."""
import argparse
from hashlib import sha256
from pathlib import Path
import signal
import time

import numpy as np

from ..qwen177 import source, tapes
from ..qwen177.engine import Model
from ..qwen177.evidence import scores
from ..qwen177.structure import Plan
from . import guard
from .curve import series
from .diagnose import PairAudit
from .fold import ANCHORS, RIDGE, Builder, FoldPlan, schedule
from .gate import Gate
from .layout import execute

DEVICE = "cuda:0"
FIRST = tapes.START - 1
CAL, HOLD = 17801, 17802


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

    def save(ids):
        private[split] = ids.tolist()
        job.m[split + "_steps"] = ids.shape[1] - tapes.START
        job.save(boundary=True)

    return tapes.sample(full, start, seed, save, private.get(split))


def _score(model, ids):
    return model.predict(ids[:, :-1], FIRST, tapes.STEPS)


def _reference(full, ids, builder=None):
    digest = sha256()

    def responses():
        for x in full.forecasts(tapes.layouts(ids[:, :-1]), FIRST, tapes.STEPS, builder):
            digest.update(np.ascontiguousarray(x))
            yield x

    stream = responses()
    base = next(stream)
    gate = Gate(base, stream)
    return base, gate, digest.hexdigest()


def _bank(job, full, cal, steps):
    private, root = job.private, job.root
    builder = None
    if "index" not in private:
        (root / "bank").mkdir()
        builder = Builder(full.plan.config, len(cal)//2, root / "bank",
                          lambda n: guard.reserve(root, n), steps)
    base, gate, digest = _reference(full, cal, builder)
    if builder is not None:
        private.update(index=builder.finish(), reference_sha=digest)
    elif digest != private["reference_sha"]:
        raise ValueError("original layouts changed on resume")
    job.m["calibration"] = gate.summary()
    job.save(boundary=True)
    return base, gate


def _sweep(job, full, cal):
    steps = schedule(full.plan.config)
    job.stage("fit_and_layouts")
    base, gate = _bank(job, full, cal, steps)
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
        audit, broken = gate.audit(_score(trial, cal), targets)
        audit.update(seconds=time.monotonic()-start, saved_bytes=full.plan.nbytes-plan.nbytes,
                     tensor_bytes=plan.nbytes, corrected_elements=plan.changed,
                     attempted_elements=plan.patched, index_bytes=getattr(trial, "index_bytes", 0),
                     net_saved_bytes=full.plan.nbytes-plan.nbytes-getattr(trial, "index_bytes", 0))
        return audit, broken

    series(job, steps, oracle)


def _sealed(root, config, state):
    if not state.get("curve_complete"):
        raise ValueError("unfinished curve")
    j = state["frozen"]
    if j == -1:
        return Plan(config)
    steps = schedule(config)
    if type(j) is not int or not 0 <= j < len(steps):
        raise ValueError("invalid seal")
    return FoldPlan(config, root / "bank", state["index"], *steps[j])


def _generate(job, name, model, initial, ref=None):
    start = time.monotonic()
    seq = tapes.greedy(model, initial)
    metrics = dict(steps=tapes.GENERATE, seconds=time.monotonic()-start,
                   resident=model.resident is not None, tensor_bytes=model.nbytes)
    if ref is not None:
        metrics["matching_tokens"] = int((seq == ref).sum())
    job.m.setdefault("generation", {})[name] = metrics
    job.save()
    return seq


def _evaluate(job, full, tokenizer, held, plan):
    m = job.m
    job.stage("held_reference")
    base, gate, _ = _reference(full, held)
    targets = held[:, tapes.START:].ravel()
    m.update(held_layouts=gate.summary(), original=scores(base, base, targets))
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
    if job.private["frozen"] >= 0:
        job.stage("held_matched_delete")
        raw = FoldPlan(full.plan.config, job.root / "bank", job.private["index"],
                       plan.suffix, plan.cut, mode="delete")
        raw_logits = _score(execute(Model(full.src, raw, full.device, job.check), layout), held)
        m["matched_deletion"], _ = gate.audit(raw_logits, targets)
        del raw_logits
    # Keep the original choice fixed regardless of these answers.
    initial = tapes.prompts(tokenizer, [tapes.GENERATION])[:1]
    tapes.disjoint(initial, held)
    tapes.disjoint(initial, np.asarray(job.private["cal"]))
    job.stage("full_generation")
    expected = _generate(job, "original", full, initial)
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
    m["fit"] = ("resident" if model.resident is not None else
                "over_card" if plan.nbytes > m["total_gpu"] else "outside_worker_budget")
    m["decoded_nonempty"] = bool(tokenizer.decode(seq[0].tolist(), skip_special_tokens=True).strip())
    m["passed_tested_scope"] = bool(m["fit"] == "resident" and m["held_pass"] and
                                    m["decoded_nonempty"] and np.array_equal(seq, expected))


def _smoke(job, full, tokenizer):
    from .test_torch import parity
    job.stage("gpu_parity")
    parity(DEVICE)
    job.stage("original_stream")
    stems = tapes.prompts(tokenizer, tapes.STEMS)[::tapes.DRAWS]
    observer = PairAudit(full.plan, len(stems)//2)
    # Diagnose the leading sign-based pair on original activations only.
    _, = full.forecasts([stems], 0, tapes.START, observer)
    job.m["residual_audit"] = observer.summary()
    del observer
    padded = np.pad(tapes.prompts(tokenizer, tapes.STEMS), ((0, 0), (0, tapes.STEPS)))
    start = time.monotonic()
    _score(full, padded)
    seconds = time.monotonic() - start
    # Worst case includes every replay. Allow extra time for layout and CPU work.
    passes = (5*len(schedule(full.plan.config)) + 14 + 2*tapes.STEPS +
              2*tapes.GENERATE + 10)
    estimate = seconds * passes * 1.4
    job.m.update(pass_s=seconds, estimated_s=estimate, budgeted_traversals=passes)
    job.check()
    if estimate + job.m["elapsed_s"] > guard.LIMIT_S:
        raise TimeoutError
    job.save(boundary=True)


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
    job.m.update(original_bytes=full.plan.nbytes, seeds=[CAL, HOLD], steps=tapes.STEPS,
                 prompt_tokens=tapes.START, draws=tapes.DRAWS, anchors=ANCHORS, ridge=RIDGE,
                 disk_limit=source.LIMIT, host_limit=guard.HOST, allocator_limit=guard.GPU,
                 resident_limit=guard.RESIDENT, time_limit=guard.LIMIT_S)
    with torch.inference_mode():
        if "pass_s" not in job.m:
            _smoke(job, full, tokenizer)
        if not job.private.get("curve_complete"):
            job.stage("calibration_sampling")
            cal = _sample(job, full, tokenizer, "cal")
            _sweep(job, full, cal)
        plan = _sealed(job.root, src.config, job.private)
        job.m.update(saved_bytes=full.plan.nbytes-plan.nbytes, sealed_bytes=plan.nbytes)
        job.stage("held_sampling")
        held = _sample(job, full, tokenizer, "held")
        _evaluate(job, full, tokenizer, held, plan)
    torch.cuda.synchronize()
    job.check()


def _timeout(*_):
    raise TimeoutError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owner-approved", action="store_true", required=True)
    parser.add_argument("--continue", dest="resume", action="store_true")
    args = parser.parse_args()
    guard.preflight(args.pin, args.out)
    job = guard.Job(args.out, args.pin, args.resume)
    try:
        signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, guard.LIMIT_S-job.before)
        _run(job)
        job.save("complete")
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
        print("178 stopped:", type(exc).__name__)
        code = 1
    raise SystemExit(code)
