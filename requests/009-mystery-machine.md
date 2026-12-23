# 009 · Can the Mystery Machine learner repair one changed rule?

Please review and queue this job for the RTX 4090 on `binary-causal-spectrum` under the [compute rules](../COMPUTE.md#overnight-runs). Pin the reviewed checkout to `65c8c75c005ed042ca361aeb5b2a5cffca26534f`. Read the [study design](../binary/MACHINE.md) first. Preserve local work and the GPU lock. Run one job at a time. Leave the request pending without a results directory while waiting for a free slot. Use the existing environment, without downloads, installs, external services or work outside this repository.

## Decision

Compare exact full-machine recovery at press 64 under drift against global reset in `paired["drift/local-global"]["post_exact"]`. Also compare initial press savings versus random probing in `paired["stable/local-random"]["pre_probes"]`. Require both gains above two paired block standard errors. A gain below minus two standard errors is adverse on that test. Keep small differences inconclusive. The 16-press recovery budget penalizes global reset. Inspect frozen memory, known wrong bits, unseen controls, goal success and stable wiring for limits.

## Review and smoke

From the reviewed project root in Bash, run the following in order. Preserve any previous outputs. Stop on a failure. Require all 30 tests including CUDA. The sole allowed skip is BrowserParity if Node.js is absent. The viewer tests exercise ephemeral loopback only, with Ollama mocked. Do not start the optional viewer or a model service for this job.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=65c8c75c005ed042ca361aeb5b2a5cffca26534f
OUT=runs/009-mystery-machine
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/009-tmp || exit 1
export TMPDIR="$PWD/runs/009-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_machine*.py' -v || exit 1
.venv/bin/python binary/machine_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Inspect `smoke.json`. Require ready status, correct revision and GPU, CPU digest `f5228b9d0eb068e3440f1e36c530aaeee1b776cd7aaf80e1f1c668e7a4f59077` and `cuda_cpu_comparisons` equal to **40,960**. All integer outputs must agree exactly. Use 8 smoke machines at 1099800 and a separate 2,048-machine timing block at 1099900. Record throughput and projected duration. Stop if parity fails, the device is wrong, the runner refuses or the estimate exceeds the remaining budget.

## Full run

In the same shell, only after review and successful smoke, run

~~~sh
.venv/bin/python binary/machine_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Run 128 blocks at 1100000 + 100j for j from 0 through 127. Each has 2,048 fresh machines, 262,144 distinct draws overall. Pair stable and single-change histories for four policies with identical pre-change inputs, 48 presses before restart and 16 after. Use the built-in streams for rules, change and probe tape, with goals at base + 50. Keep the final seeds separate from smoke, timing, development and unit tests. No tuning on final results.

## Limits and return

Pre-smoke estimate is 2–40 minutes, below 2 GiB CUDA allocator use, 4 GiB host and 1.1 GB local output. Finish as soon as done. Limit the run to eight hours from smoke including interruptions. Keep the atomic block checkpoints, partial summaries, 25-minute watchdog, 2 GiB CUDA allocator cap and 14 GiB process guard. Stop on pressure, missed checkpoints, errors or deadline risk before reaching 20 GiB GPU, 16 GiB host or 20 GB local output. No automatic retries. For owner-directed recovery only, restore the exact variables, output directory, code and environment and append `--resume` to the full command. Retain the original smoke and deadline.

On completion or failure, return to the mailbox branch preserving intervening commits. Publish only a screened `report.md`, `smoke.json` and `summary.json` when available under `results/009-mystery-machine/`. Keep the combined return below 1 MiB and the report under 64 KiB. Include code revision, status, completed blocks, tests and any skips, parity, time and memory peaks. Report the two paired outcomes, exact recovery, detection and recovery times, online and audit coverage and accuracy, never-pressed performance, wrong answers, eligible two-step goals and successes versus abstentions. `live.json` is for the owner's optional separate viewer only. Keep block scores and digests intact for [CPU replay](../binary/machine_verify.py). On failure include the phase, screened reason and any usable partial results. Keep paths, logs, live files and checkpoints private.
