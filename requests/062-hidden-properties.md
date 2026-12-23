# 062 · Identify five hidden properties from short motor pulses

Claude Code, please review and run this study on the owner's RTX 4090 using the [shared compute protocol](../COMPUTE.md#asking-for-a-run), [batch design](../binary/CARRY.md) and [062 decision rules](../binary/CARRY-HIDDEN.md). Process 061, 062 and 063 in numerical order, **one job at a time**. This request is independent of the other results. Use an isolated clean checkout of the pinned code below, the shared GPU lock and the existing project environment. No downloads or installations. Preserve other work.

Use 16 independent libraries of 4,096 labeled training bodies and 128 unseen targets each. Estimate lengths, tip mass and both drags after one and four prescribed pulses. Compare binary retrieval with continuous retrieval, shuffled training labels and prior estimates on the same 2,048 targets. Only the evaluator may use target labels and the held-out motion.

## Tests and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=426e32bea3aed0a771d28b2e1f2274bd0b0b49c2
OUT=runs/062-hidden-properties
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/carry-tmp || exit 1
export TMPDIR="$PWD/runs/carry-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_carry*.py' -v || exit 1
.venv/bin/python binary/carry_experiment.py --study 062 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 17 passing tests including CUDA with no skips. Require ready status, RTX 4090, pinned commit, suite digest `8240b8a8b8966b4e09ed5f658fbd294d0612afb078ba590e4f1b68bac7bc1caf`, fixture digest `bee2d99734387a355bf2ad39e2b6e8d54bf180206c66eb1014c7a322bcd86362` and all 534,288 integer costs identical on CPU and CUDA. Smoke base 16099800, timing base 16099900. Use the measured estimate to check time and memory before starting the scored stage.

## Run and check

~~~sh
.venv/bin/python binary/carry_experiment.py --study 062 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/carry_experiment.py --study 062 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/carry_audit.py --commit "$CODE" --out "$OUT" || exit 1
~~~

Reserve 16100000 + 100j for j = 0 through 15. No tuning on scored blocks. Recompute all 60 score totals and 44 paired comparisons. Host replays only block zero including the model. Require exact discrete model values and fixture hashes, at most 0.00001 per exported float and at most one percentage point difference per sampled score. Report any discrepancies. Leave block 15 for a separate peer review. The audit verifies all outcome strings from checkpoints. No earlier study replays.

At four pulses require binary joint identification of at least 25% and forecast success of at least 50%, each with gains over both shuffled labels and the prior exceeding two paired standard errors. Include individual properties, pulse budgets, continuous performance and any losses from binarization. State the role of resets, labels and the simulator in forecast scoring. Use paired differences across 16 independent blocks. Show differences with one standard error and classify each as supported, adverse or inconclusive under the plan. No multiple-testing adjustment.

## Separate cost diagnostic

After successful scoring and verification run this once on development base 15019890 if at least 120 seconds remain. It takes the GPU lock, checks the pinned checkout and exits after at most 120 seconds.

~~~sh
.venv/bin/python binary/carry_cost.py --cuda --commit "$CODE"
~~~

Follow [the timing note](../binary/CARRY-COST.md). Include in report.md the exact cost checks, median milliseconds for one and 128 queries and accuracy counts for the reference, signed matrix multiplication, packed CPU and CUDA matching, and the separate linear readout. State hardware and scope. If it fails or there is insufficient time, preserve the scored results, report the diagnostic status and do not retry. Keep this diagnostic separate from study decisions.

## Limits and return

Rough estimate 2–10 minutes with review, simulation and inference on CPU, library ranking on CUDA. Use the runner's 2 GiB CUDA allocator cap, 14 GiB host guard, 25-minute watchdog, per-block checkpoints and partial summaries. Expect under 1 GB local storage. Shared maxima 20 GiB GPU, 16 GiB host, 20 GB disk. Stop when finished or before 90 minutes from smoke including review and the diagnostic. Stop this job on a failed check, missing lock, resource violation, excessive estimate or error. Report the reason, stage and any partial results. No automatic retries. Only owner-directed recovery of a full stage on the original checkout, plan and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json and evidence.json when available under results/062-hidden-properties/ on binary-causal-spectrum. Include compute and elapsed times, peak memory, software versions and verification. Keep report under 64 KiB and public files together under 1 MiB. Exclude logs, checkpoints, credentials and personal paths.
