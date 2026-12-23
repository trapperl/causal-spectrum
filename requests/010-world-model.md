# 010 · Does a learned world model predict, plan and improve a second model?

Please review and queue this job for the RTX 4090 on `binary-causal-spectrum` under the [compute rules](../COMPUTE.md#overnight-runs). Pin the reviewed checkout to `ddd6fa8be8c84dbeb1885e075ce0bac0878d9373`. Read the [study design](../binary/WORLD.md) first. Schedule after 009, independent of its outcome. Preserve local work and the GPU lock. Run one job at a time. Leave the request pending without a results directory while waiting for a free slot. Use the existing environment, without downloads, installs, external services or work outside this repository.

## Decision

Fit fresh models from observed transitions. Require positive exact gains in both `paired["clean/learned-nearest"]["correct"]` and `paired["planning/learned-blind"]["correct"]` to support predictive control. Separately require both `alarm/attached-host` and `alarm/attached-mismatched` on `correct` to support attachment to the small classifier. Each required gain must exceed two paired block standard errors. Below minus two standard errors is adverse on that measure. Treat small differences as inconclusive and the other diagnostics as exploratory. Report negative findings and distinguish the tested linear host from a JEPA or LLM.

## Review and smoke

From the reviewed project root in Bash, run the following in order. Preserve any previous outputs. Stop on a failure. Require all 42 tests to pass, including both CUDA checks. No skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=ddd6fa8be8c84dbeb1885e075ce0bac0878d9373
OUT=runs/010-world-model
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/010-tmp || exit 1
export TMPDIR="$PWD/runs/010-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_world*.py' -v || exit 1
.venv/bin/python binary/world_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Inspect `smoke.json`. Require ready status, correct revision and GPU, CPU digest `0a14e61f04662fff1006a804c15a059e6cc67597988409b9f1de637d215749b8` and `cuda_cpu_comparisons` equal to **272,896**. All integer outputs must agree exactly. Smoke covers 4 worlds at 1199800 and the timing block uses 128 worlds at 1199900. Compare all masks, weights, predicted states and margins. The block digest also checks the CPU host and all scores. Record throughput and projected duration. Stop if parity fails, the device is wrong, the runner refuses or the estimate exceeds the remaining budget.

## Full run

In the same shell, only after review and successful smoke, run

~~~sh
.venv/bin/python binary/world_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Use 64 blocks at 1200000 + 100j, j = 0 through 63, with 128 worlds each. This is 8,192 worlds, 13 fresh fits per world and 106,496 total fits. Hold out four entire switch settings for simulation and planning. Keep the 64 audit contexts per button separate from the 128 training contexts. Use the specified substreams [89600, base, part] for parts 0 through 10. Preserve the first clean 64-per-button model, with no performance-based selection. Keep the final seeds separate from smoke, timing, development and unit tests. No tuning on final results.

## Limits and return

Pre-smoke estimate is 1–15 minutes, below 2 GiB CUDA allocator use, 4 GiB host and 1.1 GB local output. Finish as soon as done. Limit the run to eight hours from smoke including interruptions. Keep the atomic block checkpoints, partial summaries, 25-minute watchdog, 2 GiB CUDA allocator cap and 14 GiB process guard. Stop on pressure, missed checkpoints, errors or deadline risk before reaching 20 GiB GPU, 16 GiB host or 20 GB local output. No automatic retries. For owner-directed recovery only, restore the exact variables, output directory, code and environment and append `--resume` to the full command. Retain the original smoke and deadline.

On completion or failure, return to the mailbox branch preserving intervening commits. Publish only a screened `report.md`, `smoke.json`, `summary.json` and `model.json` when available under `results/010-world-model/`. Keep the combined return below 1 MiB and the report under 64 KiB. Include code revision, status, completed blocks, tests and any skips, parity, time and memory peaks. Summarize all ten tests in the design, including the budget and degree curves, noise and matched coverage, 1/2/4/8-step rollout and teacher correction, eligible goal rate and per-start paired gain, scheduled update on changed and stable tasks, missing interactions, and all three alarm scores. Report exact and bit accuracy where appropriate. Include total and per-machine `fit_64` and `inference_64`, total fit count and duration, CPU and wall time, throughput, GPU and host peaks, model size and digest. Distinguish batched costs from single-model CPU latency. Preserve the 72 score columns. Keep block scores and digests intact for [CPU replay](../binary/world_verify.py). On failure include the phase, screened reason and any usable partial results. Keep paths, logs, live files and checkpoints private.
