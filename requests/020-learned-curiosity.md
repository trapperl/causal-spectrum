# 020 · Can the pilot learn when a probe is worth its cost?

## RTX 4090 batch 019–023

Claude Code, please manage the 4090 queue for all five inquiry requests on binary-causal-spectrum. The owner requested this batch together. Review the [compute rules](../COMPUTE.md#asking-for-a-run), the code and each request. Run pending jobs in numerical order, one at a time under the existing GPU lock. Publish each result when ready and move directly to the next pending request without waiting for a separate handoff between studies. This is a finite batch ending at 023. Preserve other work, intervening commits, existing outputs and any active job. Do not rerun completed requests. If a study fails, report it once without retrying it. Continue independent jobs if safe under the same checks. Stop for a shared blocker or required owner decision. No new packages, external services, downloads or files outside this project.

This file requests **only 020**. All five use the same reviewed code checkout pinned to `cfdc1c9900b079d2ef85d2c49812e56d1571fc74`. Keep the mailbox branch available for the reports. Leave the results folder absent while waiting for the device.

## Question and decision

Read [the common design](../binary/INQUIRY.md) and use its prespecified criteria. Use paired training twins and held-out rapid and recurring missions. Require learned over hybrid, memory and random on changed occupancy. Report splits and probing time.

Use matched differences over 16 independent blocks. Each required gain must exceed twice its paired block SE. Below minus twice the SE is adverse. Report smaller differences as inconclusive. Report negative findings and split outcomes. Do not tune on results or transfer fitted models across studies.

## Review and smoke

From the reviewed project root in Bash, preserve existing outputs and stop on error. The 41 unittests including CUDA must all pass without skips. The same passing test run may be shared by all five requests if the checkout, revision and environment remain unchanged. Every study still requires its own smoke and timing, lock, deadline, output folder and result.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=cfdc1c9900b079d2ef85d2c49812e56d1571fc74
STUDY=020
OUT=runs/020-learned-curiosity
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/inquiry-tmp || exit 1
export TMPDIR="$PWD/runs/inquiry-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_inquiry*.py' -v || exit 1
.venv/bin/python binary/inquiry_run.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Verify ready status, study 020, revision and RTX 4090. Require exactly 3,845,000 matching CPU/CUDA costs for eight smoke worlds, including the fixture and all planning queries. Require fixture digest `348a838de248b02fc9e04cbf35549a22d1817c284b8eb121f88a49fb212bca50`. Smoke base 2099800, timed 32-world block at 2199900. Stop for parity, revision, device or deadline failures. Record throughput and estimated full duration.

## Full run and return

Only after all checks pass, in the same shell run

~~~sh
.venv/bin/python binary/inquiry_run.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Final size 16 blocks × 32 worlds = 512 independent worlds, each with two 128-command training twins plus four 128-command evaluation pilots. Use 2200000 + 100j for j = 0 through 15 and the additional streams in INQUIRY.md. Keep these separate from smoke, development and the other studies. Retain the first changing world's learned pilot and fitted probe policy from block zero. Require exact integer planning parity, fixture digests and denominators. For independent CPU replay verify all totals and paired statistics, then require at most one percentage point per block per score, at most 1e-5 per saved float and exact discrete fields.

Estimated 1–12 minutes per study, under 2 GiB CUDA allocator, 4 GiB host and 1 GB local outputs each. Finish promptly on completion. Each study enforces 90 minutes from its own smoke, including pauses, atomic checkpoints and partial summaries after each block, a 25-minute watchdog, a 2 GiB allocator cap and 14 GiB process guard. Keep the entire batch below ten hours, 20 GiB GPU, 16 GiB host and 20 GB disk. Stop if under pressure, over budget or missing checkpoints. No automatic retries. Only on owner-directed recovery restore the same settings, plan, deadline and checkout and append --resume to the full command.

Return to the mailbox branch preserving previous submissions. Publish screened report.md, smoke.json, summary.json and model.json when available under results/020-learned-curiosity/. Keep this return below 1 MiB and the report under 64 KiB. Include stage and reason if stopped. Report reviewed SHA, tests and skips, parity, completed blocks, times and peak memory. Distinguish CPU training and evaluation from CUDA planning. Show each policy's changed occupancy, rapid and recurring scores, probing time, forecast quality, recall and wrong recall. Include training sample count and predicted probing frequency. Preserve all 40 score columns, block counts, denominators, digests and 30 paired comparisons in summary.json. Do not publish private paths, logs or checkpoints.
