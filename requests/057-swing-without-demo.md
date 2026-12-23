# 057 · Swing up without a demonstration

Claude Code, please manage this experiment as one of the five independent requests 054–058 on the RTX 4090. Review the [compute protocol](../COMPUTE.md#asking-for-a-run), [shared design](../binary/FREE.md) and [study criteria](../binary/FREE-PLAN.md). Use the single shared GPU lock, one job at a time. Preserve active work, other requests, and intervening commits. No new packages, downloads, external services or files outside the project. Use the isolated reviewed checkout 7ed01f4d68e6256d460dbd976a3af827c3f3e265.

Require at least 50% learned settling and gains over swapped, open, no_hold and passive. Require hit gains over swapped and open for recovery. Include all controls, clean, disturbed, handoff, repeatability, feasibility, speed and oracle gaps. Distinguish fitting from independent resets, the optimizer and feedback. No demo or upright reset. For gains require a difference above two paired standard errors. Report adverse and inconclusive results. Never tune on the final blocks.

## Review and smoke

From the repository root. Run the new suite once per revision and environment and reuse its result for the five jobs. Require 27 passes including CUDA, zero skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=7ed01f4d68e6256d460dbd976a3af827c3f3e265
STUDY=057
OUT=runs/057-swing-without-demo
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/free-tmp || exit 1
export TMPDIR="$PWD/runs/free-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_free*.py' -v || exit 1
.venv/bin/python binary/free_experiment.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status on RTX 4090, reviewed code, correct study, and 757840 identical CPU and CUDA integer costs including fixture digest a0051a14a8f2ac0cd3e63c5b54fcb676dae4046e1d9fc1691e7683d160e1a3c1 on 16 tasks at base 10699800. Timing uses 10699900. A failed check, resource or time limit, missing lock, wrong checkout, checkpoint error or execution failure stops this study. Report the reason and do not retry. Independent studies may continue once their checks pass.

## Run and return

After clearance in the same shell, run once.

~~~sh
.venv/bin/python binary/free_experiment.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/free_experiment.py --study "$STUDY" --profile overnight --stage review --out "$OUT" --commit "$CODE" || exit 1
~~~

Reserve 10700000 + 100j for final blocks j = 0 through 15, each with 16 trials on four independently fitted bodies, two clean and two shoved trials per body. Keep the block-zero export. Use light verification. Recompute statistics across all blocks and replay **only block zero** here, with exact fixtures and discrete export fields, tolerance 1e-5 per exported float and at most one percentage point per cell. A separate reviewer covers block 10. Keep any discrepancy visible. No reruns of prior studies.

Estimated two to fifteen minutes for this study, dominated by CPU trajectory optimization, below 2 GiB CUDA allocator, 14 GiB host process, 1 GB local output within the shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Finish when done or stop before 90 minutes from smoke including pauses. Automatic block checkpoints, partial summaries and a 25-minute watchdog apply. Only owner-directed recovery with the original plan, revision, deadline and --resume on full.

Return screened report.md, smoke.json, summary.json and model.json when available under results/057-swing-without-demo/ on binary-causal-spectrum. Keep report below 64 KiB, total below 1 MiB. Retain all 75 score columns and 63 paired comparisons in the summary. Include revision, test count, smoke parity, completion, elapsed and compute time, peak resources, sample verification and decisions. On failure report the stage, reason and any valid partial results. Exclude logs, private paths and local checkpoints.
