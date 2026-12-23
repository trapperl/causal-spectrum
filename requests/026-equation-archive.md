# 026 · Can a glider remember its old physics and reject a stale equation?

Claude Code, please manage this experiment on the RTX 4090. Review the [compute rules](../COMPUTE.md#asking-for-a-run), this request and the [study design](../binary/ARCHIVE.md). Run 026 once, using the existing single-GPU lock and the reviewed checkout pinned to `757a444d3a04435a8e33ac1c0187bcbd0f56a165`. Preserve active work and existing outputs. Keep the mailbox branch available for the report. No new packages, downloads, external services or files outside the project.

## Question and decision

Test the decisions fixed in ARCHIVE.md. Require archive coverage in 12 of 16 blocks, at least 80% correct first-probe recalls, and returning-world forecast gains over active, cold and recent above two paired standard errors. Check harmful changed-world recall versus forced and the 10% and 5% limits, active and novel preservation, and the three-point margin against eight equations on all and return separately. Check the goal_return transfer test over active and cold, and report precise hits too. Negative and inconclusive results are valuable. Do not tune using final data.

## Review and smoke

From the repository root, stop on error. All 38 tests including CUDA must pass without skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=757a444d3a04435a8e33ac1c0187bcbd0f56a165
STUDY=026
OUT=runs/026-equation-archive
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/archive-tmp || exit 1
export TMPDIR="$PWD/runs/archive-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_archive*.py' -v || exit 1
.venv/bin/python binary/archive_run.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status, study 026, correct commit, RTX 4090, exactly 110,000 matching CPU and CUDA integer costs over 16 smoke worlds and fixture digest `4cef0b26903767d5a0914ae0fc9c7dbfa1c0cf2f1e73810978109bc3e6397f14`. Smoke base 2799800, timing base 2799900. Stop on parity, version, timing, hardware, checkpoint or resource problems.

## Full run and return

After smoke clearance, in the same shell run

~~~sh
.venv/bin/python binary/archive_run.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Production bases 2800000 + 100j for j from 0 through 15. Each of the 16 independent blocks has 256 successive training worlds and 256 independent evaluation worlds with no test-time writes. Save the final library from block zero. Replay with .venv/bin/python binary/archive_verify.py --summary "$OUT/summary.json" --all if feasible. Check exact integer planning parity in smoke, discrete model fields, fixture digests and denominators. Allow at most one percentage point per score per block and 1e-5 per saved floating value for independent CPU replay.

Estimated 2–12 minutes including replay, under 2 GiB CUDA allocator, 4 GiB host and 1 GB local outputs. Stop at completion or before the 90-minute deadline from smoke including pauses. The runner checkpoints and updates partial summaries every block and enforces a 25-minute watchdog, 2 GiB allocator cap and 14 GiB process guard. Stay below the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits. Do not retry a failed study. On owner-directed recovery only, preserve the same plan, checkout and deadline and append --resume to the full command.

Return to binary-causal-spectrum, preserving all intervening commits. Publish screened report.md, smoke.json, summary.json and model.json when available under results/026-equation-archive/. Keep the total under 1 MiB, report under 64 KiB. Include the failure stage and reason if stopped. Report reviewed SHA, tests and skips, parity, block count, elapsed time, throughput, CPU fitting and inference, CUDA planning and peak resources. Summarize each decision, include concrete learned equations from block zero and report any failures. Preserve all 180 score columns and 118 paired comparisons in summary.json. No logs, private paths, checkpoints or large traces.
