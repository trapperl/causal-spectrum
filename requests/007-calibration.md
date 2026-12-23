# 007 · Will fresh checks catch unfamiliar spreadsheet operations?

For local RTX 4090 review on `binary-causal-spectrum`. Use code commit `c4e9b53c98025b8f3a211ee3f4c435306cf1cbdf` and the [experiment design](../binary/TRUST.md). This run is independent of all previous results. Keep it pending until a slot is available under the [compute rules](../COMPUTE.md#overnight-runs). Preserve existing work, locks and resource guards. Use the existing project environment only. The study requires no downloads, new packages, network calls or changes outside the project.

## What to measure

Does checking frozen formulas on fresh rows reduce mistakes without giving up useful answers? Compare eight policies on the same tasks. Score an incorrect formula at 100, declining at 30 and each requested row at 1. A correct answer must match the entire 64-row table.

- Primary outcome is `paired["all/checked-original"]["loss"]`. Positive gain means lower cost with checking. A negative gain beyond two paired block standard errors counts against the hypothesis. Treat either direction within two standard errors of zero as inconclusive.
- Compare checked with refit on matched questions to isolate freezing, and exposed with original to see what extra practice alone achieves. Report the mean cost of declining everything. Flag if checked fails to beat it. Show how many questions were actually used after the fourth.
- Compare weighted with checked on clean original tasks and single-row exceptions. Also report wrong submissions on each of average, median and modular difference, and deferrals and wrong answers on indistinguishable twins. Keep negative results. Include coverage, exact correct and wrong counts, mean questions, accuracy conditional on answering, mean cost and development selections.

## Review, test and smoke

Run from the root of the reviewed code checkout, using the same shell for both stages. Stop if any check fails.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=c4e9b53c98025b8f3a211ee3f4c435306cf1cbdf
OUT=runs/007-calibration
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/007-tmp || exit 1
export TMPDIR="$PWD/runs/007-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_trust*.py' -v || exit 1
.venv/bin/python -m unittest discover -s binary -p 'test_bound*.py' -v || exit 1
.venv/bin/python binary/trust_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 20 study tests and 27 underlying tests passing, including CUDA. Inspect `smoke.json` before starting full. Require status `ready`, correct code SHA, CUDA, `cuda_cpu_comparisons` exactly 19936 and smoke digest `e1a6cf7c6111628bb93fd5d5a6c55145fd40edb64a03d5e9432c0476f0036cca`. There are 224 search trajectories with 89 exact integer outputs each. Use no tolerance. Smoke uses four examples per condition at base 899800, then times one full-size block at base 899900. Record measured time, throughput, projection and memory peaks. The throughput field divides 256 examples per condition by block seconds. Stop if the projection cannot fit the deadline.

## Full run

~~~sh
.venv/bin/python binary/trust_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Use 128 independent blocks of 256 workbooks per condition. Block j from 0 to 127 trains at 900000 + 100j, selects on base + 10 and reserves base + 20 for testing. The nine practice, nine development and ten test conditions give 294,912 practice, 294,912 development and 327,680 test tasks. Do not tune on the test cases. All CPU pilot, smoke and timing seeds are separate from the final run.

## Limits and return

Estimated before smoke at 2–30 minutes, under 2 GiB CUDA allocator use, under 4 GiB host RAM and under 1.1 GB local output. Finish as soon as complete. Hard stop eight hours from smoke start including interruptions. Checkpoint and update the partial summary atomically each block with a 25-minute progress watchdog. Retain the 2 GiB CUDA allocator cap and 14 GiB process guard. Stay below 20 GiB GPU usage, 16 GiB system memory and 20 GB local output. Stop on resource pressure, deadline risk, mismatches or errors.

Do not retry automatically. For owner-directed recovery only, restore the original environment, variables, checkout and output, then append `--resume` to the full command. Preserve the original smoke stage and deadline.

After completion or failure return to the mailbox branch. Publish only screened `smoke.json` and `summary.json` when available plus a short `report.md` in `results/007-calibration/`. Keep the combined return below 1 MiB and the report under 64 KiB. Include SHA, status, completed blocks, elapsed time, estimates, memory peaks and findings. For failures include phase, sanitized cause and partial results. Leave logs and checkpoints local. Preserve all score columns and block digests exactly as emitted so another environment can choose blocks for independent CPU replay after publication.
