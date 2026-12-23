# 042 · When should physics trust a neural correction?

Claude Code, please manage this experiment as one of the ten independent requests 035–044 on the RTX 4090. Review the [compute protocol](../COMPUTE.md#asking-for-a-run), [shared design](../binary/TRIO.md) and [study criteria](../binary/TRIO-WORLD.md). Use the single shared GPU lock, one job at a time. Preserve active work, other requests, and intervening commits. No new packages, downloads, external services or files outside the project. Use the isolated reviewed checkout 88c6212ce97470f43b618191bca68f571a614ad8.

Require the selector to beat both experts on overall tight accuracy. Evaluate shifted loads separately. Require gains over raw routing and raw correction to claim an advantage from JEPA features. Include routing fractions and plan choice. For gains require a difference above two paired standard errors. Report adverse and inconclusive results. Never tune on the final blocks.

## Review and smoke

From the repository root. Run the new suite once per revision and environment and reuse its result for the ten jobs. Require 29 passes including CUDA, zero skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=88c6212ce97470f43b618191bca68f571a614ad8
STUDY=042
OUT=runs/042-predictive-trust
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/trio-tmp || exit 1
export TMPDIR="$PWD/runs/trio-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_trio*.py' -v || exit 1
.venv/bin/python binary/trio_run.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status on RTX 4090, reviewed code, correct study, and 16144 identical CPU and CUDA integer costs including fixture digest d8a784125a8dc6303065ae41586158842f23bacd4efb88cfbba52b5cc36b3f4f on 16 tasks at base 4399800. Timing uses 4399900. A failed check, resource or time limit, missing lock, wrong checkout, checkpoint error or execution failure stops this study. Report the reason and do not retry. Independent studies may continue once their checks pass.

## Run and return

After clearance in the same shell, run once.

~~~sh
.venv/bin/python binary/trio_run.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/trio_verify.py --out "$OUT" --commit "$CODE" || exit 1
~~~

Reserve 4400000 + 100j for final blocks j = 0 through 15, each with 128 systems. Keep the block-zero export. Use light verification. Recompute statistics across all blocks and replay **only block zero** here, with exact fixtures and discrete export fields, tolerance 1e-5 per exported float and at most one percentage point per cell. A separate reviewer covers block 10. Keep any discrepancy visible. No reruns of prior studies.

Estimated under three minutes per study, below 2 GiB CUDA allocator, 14 GiB host process, 1 GB local output within the shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Finish when done or stop before 90 minutes from smoke including pauses. Automatic block checkpoints, partial summaries and a 25-minute watchdog apply. Only owner-directed recovery with the original plan, revision, deadline and --resume on full.

Return screened report.md, smoke.json, summary.json and model.json when available under results/042-predictive-trust/ on binary-causal-spectrum. Keep report below 64 KiB, total below 1 MiB. Retain all 56 score columns and 44 paired comparisons in the summary. Include revision, test count, smoke parity, completion, elapsed and compute time, peak resources, sample verification and decisions. On failure report the stage, reason and any valid partial results. Exclude logs, private paths and local checkpoints.
