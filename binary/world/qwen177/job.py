"""Job 177. Run as a module from an isolated checkout of the request pin."""
import argparse
from dataclasses import asdict
import gc
import os
from pathlib import Path
import signal
import time

import numpy as np

from . import guard, source, tapes
from .engine import Model
from .evidence import Noise, scores
from .search import Ranking, prune, recipe, restore
from .structure import Plan

DEVICE = "cuda:0"
FIRST = tapes.START - 1


def _tape(job, model, tokenizer, split):
    private = job.private
    if split == "cal":
        stems, seed = tapes.STEMS, tapes.CAL
    else:
        if split != "held" or "frozen" not in private:
            raise RuntimeError("seal the model before evaluation")
        stems, seed = tapes.UNSEEN, tapes.HOLD
    start = tapes.prompts(tokenizer, stems)
    if split == "held":
        tapes.disjoint(start, np.array(private["cal"]))

    def checkpoint(ids):
        private[split] = ids.tolist()
        job.m[split + "_steps"] = ids.shape[1] - tapes.START
        job.save(boundary=True)

    return tapes.sample(model, start, seed, checkpoint, private.get(split))


def _reference(full, tape, rank=None):
    # Predict each continuation token from its strict history. Do not include
    # even the last target in the input batch. Positions are row-major.
    predictions = full.forecasts(tapes.layouts(tape[:, :-1]), FIRST, tapes.STEPS, rank)
    base = next(predictions)
    return base, Noise(base, predictions)


def _score(model, tape):
    return model.predict(tape[:, :-1], FIRST, tapes.STEPS)


def _search(job, full, cal):
    job.stage("rank_noise")
    rank = Ranking(full.plan, len(cal)//2)
    base, noise = _reference(full, cal, rank)
    pairs, proposals = rank.finish()
    job.m.update(residual_pairs=pairs, calibration=noise.summary())
    job.stage("search")

    def oracle(trial):
        logits = _score(Model(full.src, trial, full.device, job.check), cal)
        failed = noise.fail(logits)
        if failed.any() and "first_change" not in job.m:
            job.m["first_change"] = dict(scores(base, logits, cal[:, tapes.START:].ravel()),
                                         changed=int(failed.sum()))
        return failed

    def save(plan, memory, failed, summary):
        if failed and "attempt" not in job.private:
            job.private["attempt"] = recipe(plan) + [asdict(failed)]
        job.private.update(chain=recipe(plan), witnesses=memory,
                           rejected=asdict(failed) if failed else None)
        job.m["search"] = summary
        job.save()

    plan, _ = prune(full.plan, proposals, oracle, save)
    # Seal exactly the surviving chain before allowing access to held-out data.
    job.private["frozen"] = recipe(plan)
    job.m.update(saved_bytes=full.plan.nbytes - plan.nbytes,
                 fits_card_by_weights=plan.nbytes <= job.m["total_gpu"],
                 resident_eligible=plan.nbytes <= guard.RESIDENT)
    job.save(boundary=True)


def _smoke(job, full, tokenizer):
    from .test_engine import parity
    job.stage("parity")
    parity(DEVICE)
    job.stage("stream_smoke")
    ids = tapes.prompts(tokenizer, tapes.STEMS)
    padded = np.pad(ids, ((0, 0), (0, tapes.STEPS)))
    start = time.monotonic()
    _score(full, padded)
    seconds = time.monotonic() - start
    # Two 16-step samples, two noise passes, first proposal, compact or
    # streamed evaluation, control build and two eight-step generations.
    # Allow extra for multi-layout arithmetic, discovery and packing.
    estimate = (2*tapes.STEPS + 2*tapes.GENERATE + 10) * seconds * 1.25
    job.m.update(pass_s=seconds, estimated_first_change_s=estimate)
    job.check()
    if job.m["elapsed_s"] + estimate > guard.LIMIT["run"]:
        raise TimeoutError
    job.save(boundary=True)


def _generate(job, name, model, initial, reference=None):
    start = time.monotonic()
    seq = tapes.greedy(model, initial)
    seconds = time.monotonic() - start
    measured = dict(steps=tapes.GENERATE, seconds=seconds,
                    resident=model.resident is not None, tensor_bytes=model.nbytes)
    if reference is not None:
        measured["matching_tokens"] = int((seq == reference).sum())
    job.m.setdefault("generation", {})[name] = measured
    job.save()
    return seq


def _evaluate(job, full, tokenizer, held, plan):
    import torch
    job.stage("held_reference")
    base, noise = _reference(full, held)
    targets = held[:, tapes.START:].ravel()
    job.m["held_noise"] = noise.summary()
    job.m["full"] = scores(base, base, targets)
    job.stage("held_structured")
    model = Model(full.src, plan, DEVICE, job.check)
    pred = _score(model, held)
    job.m["structured"] = dict(scores(base, pred, targets),
                               changed=int(noise.fail(pred).sum()))
    # No change to the sealed chain, even on failure.
    generation = tapes.prompts(tokenizer, [tapes.GENERATION])[:1]
    tapes.disjoint(generation, held)
    tapes.disjoint(generation, np.asarray(job.private["cal"]))
    job.stage("full_generation")
    reference = _generate(job, "full", full, generation)
    if plan.nbytes <= guard.EXPORT:
        job.stage("compact_reload")
        source.reserve(job.root, plan.nbytes + (8 << 20))
        compact = job.root / "compact"
        model.materialize(compact)
        torch.cuda.empty_cache()
        model = Model(compact, plan, DEVICE, job.check)
        if job.m["resident_eligible"]:
            model.load()
        if not np.array_equal(pred, _score(model, held)):
            raise ValueError("compact readback mismatch")
        job.m["reload_matched"] = True
    job.m["fit"] = ("resident" if model.resident is not None else
                    "over_card" if not job.m["fits_card_by_weights"] else "outside_worker_budget")
    job.stage("structured_generation")
    seq = _generate(job, "structured", model, generation, reference)
    job.m["decoded_nonempty"] = bool(tokenizer.decode(seq[0].tolist(), skip_special_tokens=True).strip())
    job.m["passed_tested_scope"] = bool(
        job.m["decoded_nonempty"] and model.resident is not None
        and job.m["structured"]["changed"] == 0 and np.array_equal(seq, reference))
    del pred, model
    gc.collect()
    torch.cuda.empty_cache()
    job.stage("rounded_control")
    control = Model(full.src, full.plan, DEVICE, job.check).load(rounded=True)
    pred = _score(control, held)
    job.m["rounded"] = dict(scores(base, pred, targets), changed=int(noise.fail(pred).sum()),
                           tensor_bytes=control.nbytes,
                           bits_per_parameter=16*control.nbytes/full.plan.nbytes)
    _generate(job, "rounded", control, generation, reference)


def _run(job):
    job.enable_pause()
    import torch
    from transformers import AutoTokenizer
    job.stage("source_verify")
    src = source.Source(job.root, job.check)
    tokenizer = AutoTokenizer.from_pretrained(str(src.path), local_files_only=True,
                                               trust_remote_code=False)
    job.start_cuda()
    full = Model(src, Plan(src.config), DEVICE, job.check)
    if full.plan.nbytes != source.TENSOR_BYTES:
        raise ValueError("parameter count")
    job.m.update(full_tensor_bytes=full.plan.nbytes, seeds=[tapes.CAL, tapes.HOLD],
                 draws=tapes.DRAWS, sample_steps=tapes.STEPS, prompt_tokens=tapes.START,
                 gpu_allocator_limit=guard.GPU, resident_limit=guard.RESIDENT,
                 host_limit=guard.HOST, disk_limit=source.LIMIT)
    with torch.inference_mode():
        if "pass_s" not in job.m:
            _smoke(job, full, tokenizer)
        job.stage("cal_sample")
        cal = _tape(job, full, tokenizer, "cal")
        if "frozen" not in job.private:
            _search(job, full, cal)
        plan = restore(src.config, job.private["frozen"])
        if plan.nbytes != job.m["search"]["tensor_bytes"]:
            raise ValueError("sealed plan mismatch")
        job.stage("held_sample")
        held = _tape(job, full, tokenizer, "held")
        _evaluate(job, full, tokenizer, held, plan)
    torch.cuda.synchronize()
    job.check()


def _timeout(*_):
    raise TimeoutError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("download", "run"))
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--owner-100gb", action="store_true", required=True)
    parser.add_argument("--owner-long-run", action="store_true", required=True)
    parser.add_argument("--continue", dest="resume", action="store_true")
    args = parser.parse_args()
    guard.preflight(args.pin, args.out)
    packages = guard.versions()
    if args.task == "download":
        if args.resume:
            raise ValueError("no download retry")
        args.out.mkdir(parents=True)
    else:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    job = guard.Job(args.out, args.task, args.pin, packages, args.resume)
    try:
        remaining = guard.LIMIT[args.task] - job.before
        if remaining <= 0:
            raise TimeoutError
        signal.signal(signal.SIGALRM, _timeout)
        signal.setitimer(signal.ITIMER_REAL, remaining)
        if args.task == "download":
            job.stage("official_qwen")
            source.download(job.root, job.check)
            job.m.update(shards=len(source.SHARDS), tensor_bytes=source.TENSOR_BYTES,
                         license_check=True)
        else:
            _run(job)
        job.check()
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
        print("177 stopped:", type(exc).__name__)
        code = 1
    raise SystemExit(code)
