# 025 · Can a growing mathematical library accelerate learning?

Claude Code, please manage this experiment on the RTX 4090. Review the [compute rules](../COMPUTE.md#asking-for-a-run), this request and the [study design](../binary/CUMULATIVE.md). Run 025 once, using the existing single-GPU lock and the reviewed checkout pinned to `911e2e73da1d9ef6f8b975d04279b0af708102fc`. Preserve active work and existing outputs. Keep the mailbox branch available for the report. No new packages, downloads, external services or files outside the project.

## Question and decision

Test the separate decisions in CUMULATIVE.md. Does the model require fewer probes as it learns? Does its second 64-world gain exceed its first? Require each gain above twice its paired block standard error. Check mixtures with the same library but pairs disabled and require at least 75% pair use at 128. Test adaptation against the frozen copy and quantify forgetting, relearning and compression. Negative or inconclusive results are valuable. Do not tune using final data.

## Review and smoke

From the repository root, stop on error. All 32 tests including CUDA must pass without skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=911e2e73da1d9ef6f8b975d04279b0af708102fc
STUDY=025
OUT=runs/025-cumulative-library
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/cumulative-tmp || exit 1
export TMPDIR="$PWD/runs/cumulative-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_cumulative*.py' -v || exit 1
.venv/bin/python binary/cumulative_run.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status, study 025, correct commit, RTX 4090, exactly 50,000 matching CPU and CUDA integer costs over 16 smoke worlds and fixture digest `138dceabffba588ec82c704ea67b328b705841c808d61c55ef3c27d79d314e08`. Smoke base 2699800, timing base 2699900. Stop on parity, version, timing, hardware, checkpoint or resource problems.

## Full run and return

After smoke clearance, in the same shell run

~~~sh
.venv/bin/python binary/cumulative_run.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Production bases 2700000 + 100j for j from 0 through 15. Each of the 16 independent blocks has 256 successive training worlds and a separate 32-world panel scored at nine checkpoints. Save the final library from block zero. Replay with .venv/bin/python binary/cumulative_verify.py --summary "$OUT/summary.json" --all if feasible. Check exact integer planning parity in smoke, discrete model fields, fixture digests and denominators. Allow at most one percentage point per score per block and 1e-5 per saved floating value for independent CPU replay.

Estimated 2–12 minutes including replay, under 2 GiB CUDA allocator, 4 GiB host and 1 GB local outputs. Stop at completion or before the 90-minute deadline from smoke including pauses. The runner checkpoints and updates partial summaries every block and enforces a 25-minute watchdog, 2 GiB allocator cap and 14 GiB process guard. Stay below the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits. Do not retry a failed study. On owner-directed recovery only, preserve the same plan, checkout and deadline and append --resume to the full command.

Return to binary-causal-spectrum, preserving all intervening commits. Publish screened report.md, smoke.json, summary.json and model.json when available under results/025-cumulative-library/. Keep the total under 1 MiB, report under 64 KiB. Include the failure stage and reason if stopped. Report reviewed SHA, tests and skips, parity, block count, elapsed time, throughput, CPU fitting and scoring, CUDA planning and peak resources. Summarize each decision, include concrete learned equations from block zero and report any failures. Preserve all 328 score columns and 239 paired comparisons in summary.json. No logs, private paths, checkpoints or large traces.
