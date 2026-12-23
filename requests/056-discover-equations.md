# 056 · Discover equations from a broader vocabulary

Claude Code, please manage this experiment as one of the five independent requests 054–058 on the RTX 4090. Review the [compute protocol](../COMPUTE.md#asking-for-a-run), [shared design](../binary/FREE.md) and [study criteria](../binary/FREE-FIT.md). Use the single shared GPU lock, one job at a time. Preserve active work, other requests, and intervening commits. No new packages, downloads, external services or files outside the project. Use the isolated reviewed checkout 7ed01f4d68e6256d460dbd976a3af827c3f3e265.

Require sparse gains over direct and noisy on each of forecast, velocity and rollout. Require at least 90% exact numerator support and 95% denominator success. Check tighter comparisons against dense separately and split by geometry. Include assumptions and measurement precision. For gains require a difference above two paired standard errors. Report adverse and inconclusive results. Never tune on the final blocks.

## Review and smoke

From the repository root. Run the new suite once per revision and environment and reuse its result for the five jobs. Require 27 passes including CUDA, zero skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=7ed01f4d68e6256d460dbd976a3af827c3f3e265
STUDY=056
OUT=runs/056-discover-equations
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/free-tmp || exit 1
export TMPDIR="$PWD/runs/free-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_free*.py' -v || exit 1
.venv/bin/python binary/free_experiment.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status on RTX 4090, reviewed code, correct study, and 10576 identical CPU and CUDA integer costs including fixture digest 57eaacb02e7642966b3302d03df3068d18b2a9815590108f8f3f18c28cc68cb9 on 16 tasks at base 10599800. Timing uses 10599900. A failed check, resource or time limit, missing lock, wrong checkout, checkpoint error or execution failure stops this study. Report the reason and do not retry. Independent studies may continue once their checks pass.

## Run and return

After clearance in the same shell, run once.

~~~sh
.venv/bin/python binary/free_experiment.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/free_experiment.py --study "$STUDY" --profile overnight --stage review --out "$OUT" --commit "$CODE" || exit 1
~~~

Reserve 10600000 + 100j for final blocks j = 0 through 15, each with 64 systems per main cohort. Keep the block-zero export. Use light verification. Recompute statistics across all blocks and replay **only block zero** here, with exact fixtures and discrete export fields, tolerance 1e-5 per exported float and at most one percentage point per cell. A separate reviewer covers block 3. Keep any discrepancy visible. No reruns of prior studies.

Estimated under five minutes for this study, below 2 GiB CUDA allocator, 14 GiB host process, 1 GB local output within the shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Finish when done or stop before 90 minutes from smoke including pauses. Automatic block checkpoints, partial summaries and a 25-minute watchdog apply. Only owner-directed recovery with the original plan, revision, deadline and --resume on full.

Return screened report.md, smoke.json, summary.json and model.json when available under results/056-discover-equations/ on binary-causal-spectrum. Keep report below 64 KiB, total below 1 MiB. Retain all 48 score columns and 36 paired comparisons in the summary. Include revision, test count, smoke parity, completion, elapsed and compute time, peak resources, sample verification and decisions. On failure report the stage, reason and any valid partial results. Exclude logs, private paths and local checkpoints.
