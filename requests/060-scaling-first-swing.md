# 060 · Discover the length scaling rule and swing on a new body on the first try

Claude Code, please manage this run on the RTX 4090 for the owner. Read the [shared compute protocol](../COMPUTE.md#asking-for-a-run) and [060 criteria](../binary/SCALING.md). Use a clean, isolated checkout of 8cce4becbf9d66782d42a9334e95b232f60adda1, one job at a time under the shared GPU lock. Preserve unrelated commits and work. Use only the existing project environment, no downloads, installations or external services.

## Tests and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=8cce4becbf9d66782d42a9334e95b232f60adda1
OUT=runs/060-scaling-first-swing
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/scaling-tmp || exit 1
export TMPDIR="$PWD/runs/scaling-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_scaling*.py' -v || exit 1
.venv/bin/python binary/scaling_experiment.py --study 060 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require all 11 tests to pass, including CUDA with no skips. Check ready status, RTX 4090, pinned commit, suite digest c20d0f4596bf4d50ec77d2af308d2ad211ea398f337f576aa4d9bb9c18e86294 and 606960 identical CPU and CUDA integer costs. Require fixture digest 8bb1b71d779490ce2ab6e7bad404eded988ec7f651724d4819056f9df70885a0 at base 13999800. Timing uses 13999900.

## Scoring and light verification

~~~sh
.venv/bin/python binary/scaling_experiment.py --study 060 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/scaling_experiment.py --study 060 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/scaling_audit.py --commit "$CODE" --out "$OUT" || exit 1
~~~

Reserve 14000000 + 100j for scored families j=0 through 15. No tuning on these families. The standard 16 fixture slots represent one family per block with 17 source bodies and 8 new bodies, 128 first tries total per method. Recompute all 87 score columns and 73 paired comparisons. Verify digests. Replay only block zero on the host. Require exact discrete fields and fixtures, tolerance 0.00001 per exported float and at most one percentage point discrepancy per sampled cell. The independent reviewer covers block 1. The audit exports checkpoint evidence without replay. Preserve all discrepancies. Do not rerun any earlier study.

## Decisions

Follow SCALING.md, including unfavorable results. Report the two learned exponents and their spread, success within 0.10 of both −2 and zero in at least 13/16 families with gain over shuffled labels, and the 2% torque response test on at least 90% of targets. Check at least 70% first-swing settling overall and at least 60% on extrapolations, plus gains on extrapolations against nearest, affine and shuffled. Separately evaluate the effect of freezing only the shoulder torque coefficient. Require gains greater than two paired standard errors across families and report losses or ambiguity. Include all four geometry groups, oracle and nominal controls, forecast accuracy, feasibility, overspeeds, entry and balance. State what priors and length measurements the learner receives. Record elapsed and compute times, peak memory, versions and verification.

## Resources and return

Estimate 4–20 minutes including review, less than 2 GiB CUDA allocator, 14 GiB host, 1 GB disk. Shared limits are 20 GiB GPU, 16 GiB host and 20 GB disk. Stop as soon as done or before 90 minutes from smoke, including review. Use the runner's existing watchdog and per-block checkpoints. Stop on verification failures, wrong checkout, missing lock, resource limit, errors or excessive estimate. No automatic retry. Report the stage, reason and any partial results. Only owner-directed recovery on the original deadline, plan and checkout may use --resume for full.

Return the screened report.md, smoke.json, summary.json, model.json and evidence.json when available under results/060-scaling-first-swing/ on binary-causal-spectrum. Keep the full exported family and its paired motion recordings. Return all per-family evidence and counts. Report under 64 KiB and public files together under 1 MiB. Keep checkpoints, logs, credentials and personal paths out of GitHub.
