# 052 · Balance from observations and read out gravity

Claude Code, please manage this experiment as one of the nine independent requests 045–053 on the RTX 4090. Review the [compute protocol](../COMPUTE.md#asking-for-a-run), [shared design](../binary/PENDULUM.md) and [study criteria](../binary/PEND-DISCOVER.md). Use the single shared GPU lock, one job at a time. Preserve active work, other requests, and intervening commits. No new packages, downloads, external services or files outside the project. Use the isolated reviewed checkout 6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b.

Require higher settle for the free local fit than nominal, swapped and passive. Report kinematics, oracle, stability, recovery and clean trials separately. Also apply the gravity criteria in PENDULUM.md. Include the calibrated versus fixed and permuted paired comparisons from block scores. Report ratio, 2% thresholds and 16-reset results. Readout supervision and fixed mechanics must be explicit. For gains require a difference above two paired standard errors. Report adverse and inconclusive results. Never tune on the final blocks.

## Review and smoke

From the repository root. Run the new suite once per revision and environment and reuse its result for the nine jobs. Require 25 passes including CUDA, zero skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=6b44941cd1f7e2f139a2bb8b5760bb17c45bf71b
STUDY=052
OUT=runs/052-blind-balance
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/pend-tmp || exit 1
export TMPDIR="$PWD/runs/pend-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_pend*.py' -v || exit 1
.venv/bin/python binary/pend_experiment.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status on RTX 4090, reviewed code, correct study, and 666000 identical CPU and CUDA integer costs including fixture digest 890ab9804d25598c5587fb93529bba9746ece8be59f48ac6ee2bff504c3bf47d on 16 tasks at base 8199800. Timing uses 8199900. A failed check, resource or time limit, missing lock, wrong checkout, checkpoint error or execution failure stops this study. Report the reason and do not retry. Independent studies may continue once their checks pass.

## Run and return

After clearance in the same shell, run once.

~~~sh
.venv/bin/python binary/pend_experiment.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/pend_experiment.py --study "$STUDY" --profile overnight --stage review --out "$OUT" --commit "$CODE" || exit 1
~~~

Reserve 8200000 + 100j for final blocks j = 0 through 15, each with 128 systems. Keep the block-zero export. Use light verification. Recompute statistics across all blocks and replay **only block zero** here, with exact fixtures and discrete export fields, tolerance 1e-5 per exported float and at most one percentage point per cell. A separate reviewer covers block 5. Keep any discrepancy visible. No reruns of prior studies.

Estimated under three minutes per study, below 2 GiB CUDA allocator, 14 GiB host process, 1 GB local output within the shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Finish when done or stop before 90 minutes from smoke including pauses. Automatic block checkpoints, partial summaries and a 25-minute watchdog apply. Only owner-directed recovery with the original plan, revision, deadline and --resume on full.

Return screened report.md, smoke.json, summary.json and model.json when available under results/052-blind-balance/ on binary-causal-spectrum. Keep report below 64 KiB, total below 1 MiB. Retain all 62 score columns and 49 paired comparisons in the summary. Include revision, test count, smoke parity, completion, elapsed and compute time, peak resources, sample verification and decisions. On failure report the stage, reason and any valid partial results. Exclude logs, private paths and local checkpoints.
