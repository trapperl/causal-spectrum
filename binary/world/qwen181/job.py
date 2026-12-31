"""181. Quick offline BF16 check and streamed diagnostic. No full-run mode."""
import argparse
from pathlib import Path
import signal
import time

import numpy as np

from ..qwen177 import source
from ..qwen177.structure import Plan
from ..qwen180.engine import Model
from . import contexts, guard
from .fit import CUTOFF, Unsupported
from .quick import compare
from .shared import RANK, payload

DEVICE = "cuda:0"


def _run(job):
    import torch
    from transformers import AutoTokenizer
    from ..qwen180.test_engine import parity as read_check
    from .test_fit import parity as factor_check
    from .test_quick import parity as path_check

    job.stage("source_verify")
    src = source.Source(guard.SOURCE, job.check)
    tokenizer = AutoTokenizer.from_pretrained(str(src.path), local_files_only=True,
                                               trust_remote_code=False)
    discovery, evaluation = contexts.batches(tokenizer)
    if (discovery.shape != (128, contexts.FIRST+16)
            or evaluation.shape != (32, contexts.FIRST+9)):
        raise ValueError("unexpected context split")
    fixed, factors = payload()
    plan = Plan(src.config)
    if plan.nbytes != source.TENSOR_BYTES or fixed + factors > guard.RESIDENT:
        raise ValueError("out-of-budget tensor plan")
    job.m.update(original_bytes=plan.nbytes, fixed_bytes=fixed, factor_bytes=factors,
                 projected_tensor_bytes=fixed+factors, margin_bytes=guard.RESIDENT-fixed-factors,
                 host_limit=guard.HOST, allocator_limit=guard.GPU, disk_limit=source.LIMIT,
                 resident_limit=guard.RESIDENT, readout="tiled_fp32", support_cutoff=CUTOFF,
                 discovery_starts=len(discovery), evaluation_starts=len(evaluation),
                 discovery_token_types=int(np.unique(discovery[:, contexts.FIRST:]).size),
                 first_prefix=contexts.FIRST+1, deterministic_text=True)
    job.start_cuda()
    with torch.inference_mode():
        job.stage("gpu_parity")
        for test in (read_check, factor_check, path_check):
            test(DEVICE)
            job.check()
        job.m["gpu_parity"] = True
        compare(job, Model(src, plan, DEVICE, job.check), discovery, evaluation,
                contexts.FIRST, RANK)
        torch.cuda.synchronize()
        job.check()
    if fixed + job.m["streamed_factor_bytes_per_arm"] != job.m["projected_tensor_bytes"]:
        raise ValueError("measured tensor total differs from plan")


def _timeout(*_):
    raise TimeoutError


def launch(job, seconds):
    """Bound this invocation even when a comparison or a stage takes too long."""
    try:
        job.m["time_limit_s"] = seconds
        signal.signal(signal.SIGALRM, _timeout)
        left = min(seconds, guard.LIMIT_S - job.m["prior_s"]) - (time.monotonic()-job.start)
        if left <= 0:
            raise TimeoutError
        signal.setitimer(signal.ITIMER_REAL, left)
        try:
            _run(job)
        except Unsupported as exc:
            job.m["support_stop"] = exc.stats
            job.save("inconclusive")
            return 2
        job.save("checked")
        return 0
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        job.m["failure"] = type(exc).__name__
        if not job.finished:
            job.save("time_stop" if isinstance(exc, TimeoutError) else "failed")
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        job.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quick", action="store_true", required=True)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    if not 0 < args.seconds <= guard.QUICK_S:
        parser.error("invalid quick time limit")
    guard.preflight(args.pin, args.out)
    return launch(guard.Job(args.out, args.pin), args.seconds)


if __name__ == "__main__":
    try:
        code = main()
    except Exception as exc:
        print("181 stopped", type(exc).__name__)
        code = 1
    raise SystemExit(code)
