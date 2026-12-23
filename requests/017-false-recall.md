# 017 · Will familiar motors fool the memory when the rest of the physics differs?

## RTX 4090 batch 014–018

Claude Code, please manage the 4090 queue for all five patrol requests on binary-causal-spectrum. The owner requested this batch together. Review the [compute rules](../COMPUTE.md#asking-for-a-run), the code and each request. Run pending jobs in numerical order, one at a time under the existing GPU lock. Publish each result when ready and move directly to the next pending request without waiting for a separate handoff between studies. This is a finite batch ending at 018. Preserve other work, intervening commits, existing outputs and any active job. Do not rerun completed requests. If a study fails, report it once without retrying it. Continue independent jobs if safe under the same checks. Stop for a shared blocker or required owner decision. No new packages, external services, downloads or files outside this project.

This file requests **only 017**. All five use the same reviewed code checkout pinned to `0056c069b75333095ac8aa23f6478eed0c4dc9de`. Keep the mailbox branch available for the reports. Leave the results folder absent while waiting for the device.

## Question and decision

Run A B C D E F with three deceptive near matches. Read [the common design](../binary/PATROL.md) and use its prespecified criteria. Require at most 5% last_wrong, at most 10% ever_wrong, and the lower bound (memory minus adaptive on changed occupancy minus two SE) above minus three percentage points. Check the two 016 recall thresholds as a positive control before declaring discrimination. If unavailable, report the discrimination claim as unresolved.

Use matched differences over 16 independent blocks. Each required gain must exceed twice its paired block SE. Below minus twice the SE is adverse. Report smaller differences as inconclusive. Report negative findings and split outcomes. Do not tune on results or transfer fitted models across studies.

## Review and smoke

From the reviewed project root in Bash, preserve existing outputs and stop on error. The 35 unittests including CUDA must all pass without skips. The same passing test run may be shared by all five requests if the checkout, revision and environment remain unchanged. Every study still requires its own smoke and timing, lock, deadline, output folder and result.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=0056c069b75333095ac8aa23f6478eed0c4dc9de
STUDY=017
OUT=runs/017-false-recall
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/patrol-tmp || exit 1
export TMPDIR="$PWD/runs/patrol-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_patrol*.py' -v || exit 1
.venv/bin/python binary/patrol_run.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Verify ready status, study 017, revision and RTX 4090. Require exactly 1,922,500 matching CPU/CUDA costs for four smoke worlds (625 costs for one fixture plus six controllers × 128 decisions per world). Require fixture digest `18b1c8fd01344a771664f1da2b204f8fd1790c3cb4f8b73b44044f592a008b78`. Smoke base 1599800, timed 32-world block at 1899900. Stop for parity, revision, device or deadline failures. Record throughput and estimated full duration.

## Full run and return

Only after all checks pass, in the same shell run

~~~sh
.venv/bin/python binary/patrol_run.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Final size 16 blocks × 32 worlds = 512 independent worlds, each with six matched controllers and 128 commands per controller. Use 1900000 + 100j for j = 0 through 15 and the streams in PATROL.md. Keep these separate from smoke, development and the other studies. Retain the first changing world's memory controller from block zero. Require exact integer planning parity, fixture digests and denominators. For independent CPU replay verify all totals and paired statistics, then require at most one percentage point per block per score, at most 1e-5 per saved float and exact discrete fields.

Estimated 1–8 minutes per study, under 2 GiB CUDA allocator, 4 GiB host and 1 GB local outputs each. Finish promptly on completion. Each study enforces 90 minutes from its own smoke, including pauses, atomic checkpoints and partial summaries after each block, a 25-minute watchdog, a 2 GiB allocator cap and 14 GiB process guard. Keep the entire batch below ten hours, 20 GiB GPU, 16 GiB host and 20 GB disk. Stop if under pressure, over budget or missing checkpoints. No automatic retries. Only on owner-directed recovery restore the same settings, plan, deadline and checkout and append --resume to the full command.

Return to the mailbox branch preserving previous submissions. Publish screened report.md, smoke.json, summary.json and model.json when available under results/017-false-recall/. Keep this return below 1 MiB and the report under 64 KiB. Include stage and reason if stopped. Report reviewed SHA, tests and skips, parity, completed blocks, times and peak memory. Distinguish CPU fitting, online learning and vision from CUDA planning. Include all six controllers' occupancy, changed/stable splits, targets reached, time spent probing, forecast quality, stable alarms, event recovery and memory audit. Preserve all 105 score columns, block counts, denominators, digests and 72 paired comparisons. Do not publish private paths, logs or checkpoints.
