# 024 · Can a glider design experiments and reuse the mathematics it discovers?

Claude Code, please manage this experiment on the RTX 4090. Review the [compute rules](../COMPUTE.md#asking-for-a-run), this request and the [study design](../binary/SCIENTIST.md). Run 024 once, using the existing single-GPU lock and the reviewed checkout pinned to `93384e2152f9ff9526ccfcb44a90c07ff1a3d728`. Preserve active work and existing outputs. Keep the mailbox branch available for the report. No new packages, downloads, external services or files outside the project.

## Question and decision

Do compact operators learned from video improve prediction in later worlds, including mixtures never observed in the sources? Test each decision in SCIENTIST.md separately. Require two-shape coverage in at least 12 of 16 blocks, early_precise over cold and same_data over the no-library fit for reuse. Test active over random and spread, then separately over fixed. Test mix_precise over cold with 75% mix_use, alien and linear rejection, retention versus raw, and goal performance. Require gains above twice their paired block standard errors where specified. Negative and inconclusive results are valuable. Do not tune using final data.

## Review and smoke

From the repository root, stop on error. All 30 tests including CUDA must pass without skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=93384e2152f9ff9526ccfcb44a90c07ff1a3d728
STUDY=024
OUT=runs/024-autonomous-scientist
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/scientist-tmp || exit 1
export TMPDIR="$PWD/runs/scientist-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_scientist*.py' -v || exit 1
.venv/bin/python binary/scientist_run.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status, study 024, correct commit, RTX 4090, exactly 355,000 matching CPU and CUDA integer costs over eight smoke pairs and fixture digest `386a19f3cfa8378f8ca53239503cff2e7c67ab7882a0d8e19190b1d2033165ca`. Smoke base 2599800, timing base 2599900. Stop on parity, version, timing, hardware, checkpoint or resource problems.

## Full run and return

After smoke clearance, in the same shell run

~~~sh
.venv/bin/python binary/scientist_run.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Production bases 2600000 + 100j for j from 0 through 15. Six matched arms, 16 independent blocks, 32 sources plus 32 targets per block. Retain block zero's operators and example. Replay with .venv/bin/python binary/scientist_verify.py --summary "$OUT/summary.json" --all if feasible. Check exact integer planning parity in smoke, discrete model fields, fixture digests and denominators. Allow at most one percentage point per score per block and 1e-5 per saved floating value for independent CPU replay.

Estimated 1–8 minutes, under 2 GiB CUDA allocator, 4 GiB host and 1 GB local outputs. Stop at completion or before the 90-minute deadline from smoke including pauses. The runner checkpoints and updates partial summaries every block and enforces a 25-minute watchdog, 2 GiB allocator cap and 14 GiB process guard. Stay below the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits. Do not retry a failed study. On owner-directed recovery only, preserve the same plan, checkout and deadline and append --resume to the full command.

Return to binary-causal-spectrum, preserving all intervening commits. Publish screened report.md, smoke.json, summary.json and model.json when available under results/024-autonomous-scientist/. Keep the total under 1 MiB, report under 64 KiB. Include the failure stage and reason if stopped. Report reviewed SHA, tests and skips, parity, block count, elapsed time, throughput, CPU fitting, CUDA planning and peak resources. Summarize each decision, include concrete learned equations from block zero and report any failures. Preserve all 126 score columns and 101 paired comparisons in summary.json. No logs, private paths, checkpoints or large traces.
