# 061 · Can two calibration bodies replace 17 after transfer?

Claude Code, please review and run this study on the owner's RTX 4090 using the [shared compute protocol](../COMPUTE.md#asking-for-a-run), [batch design](../binary/CARRY.md) and [061 decision rules](../binary/CARRY-TRANSFER.md). Process 061, 062 and 063 in numerical order, **one job at a time**. This request is independent of the other results. Use an isolated clean checkout of the pinned code below, the shared GPU lock and the existing project environment. No downloads or installations. Preserve other work.

Fit powers from three donor families. Test on eight new targets in a fourth family per block, 128 targets overall. Each block has 16 fixture slots and 96 first attempts across 12 methods. No target probes. Keep optimizer seed and sensor noise matched. Each donor uses 17 histories, so report those costs separately from new-family calibration.

## Tests and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=426e32bea3aed0a771d28b2e1f2274bd0b0b49c2
OUT=runs/061-transfer-families
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/carry-tmp || exit 1
export TMPDIR="$PWD/runs/carry-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_carry*.py' -v || exit 1
.venv/bin/python binary/carry_experiment.py --study 061 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 17 passing tests including CUDA with no skips. Require ready status, RTX 4090, pinned commit, suite digest `8240b8a8b8966b4e09ed5f658fbd294d0612afb078ba590e4f1b68bac7bc1caf`, fixture digest `76bcfd548c4cb9c236b186c3d4fb9f48423e62eaecb81b808bd2fed46a17f8f5` and all 1,033,360 integer costs identical on CPU and CUDA. Smoke base 15999800, timing base 15999900. Use the measured estimate to check time and memory before starting the scored stage.

## Run and check

~~~sh
.venv/bin/python binary/carry_experiment.py --study 061 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/carry_experiment.py --study 061 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/carry_audit.py --commit "$CODE" --out "$OUT" || exit 1
~~~

Reserve 16000000 + 100j for j = 0 through 15, including donor offsets +1, +2 and +3. No tuning on scored blocks. Recompute all 116 score totals and 104 paired comparisons. Host replays only block zero including the model. Require exact discrete model values and fixture hashes, at most 0.00001 per exported float and at most one percentage point difference per sampled score. Report any discrepancies. Leave block 8 for a separate peer review. The audit verifies all outcome strings from checkpoints. No earlier study replays.

On the 96 outside-range targets require carry2 settlement of at least 60% and gains over both fresh2 and near2 exceeding two paired standard errors. Test closeness to full17 separately with the −10 point settlement margin, 90% forecast requirement and +5 point overspeed margin in the plan. Report all 0, 1, 2, 4 and 17 body budgets, stale and oracle controls, geometry splits, feasibility and speed violations. Use paired differences across 16 independent blocks. Show differences with one standard error and classify each as supported, adverse or inconclusive under the plan. No multiple-testing adjustment.

## Limits and return

Rough estimate 6–25 minutes with review, simulation, fitting and trajectory optimization on CPU, motor ranking on CUDA. Use the runner's 2 GiB CUDA allocator cap, 14 GiB host guard, 25-minute watchdog, per-block checkpoints and partial summaries. Expect under 1 GB local storage. Shared maxima 20 GiB GPU, 16 GiB host, 20 GB disk. Stop when finished or before 90 minutes from smoke including review. Stop this job on a failed check, missing lock, resource violation, excessive estimate or error. Report the reason, stage and any partial results. No automatic retries. Only owner-directed recovery of a full stage on the original checkout, plan and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json and evidence.json when available under results/061-transfer-families/ on binary-causal-spectrum. Include compute and elapsed times, peak memory, software versions and verification. Keep report under 64 KiB and public files together under 1 MiB. Exclude logs, checkpoints, credentials and personal paths.
