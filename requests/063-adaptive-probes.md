# 063 · Does personalizing the next intervention help?

Claude Code, please review and run this study on the owner's RTX 4090 using the [shared compute protocol](../COMPUTE.md#asking-for-a-run), [batch design](../binary/CARRY.md) and [063 decision rules](../binary/CARRY-ACTIVE.md). Process 061, 062 and 063 in numerical order, **one job at a time**. This request is independent of the other results. Use an isolated clean checkout of the pinned code below, the shared GPU lock and the existing project environment. No downloads or installations. Preserve other work.

Generate 16 fresh libraries of 4,096 training bodies and 128 unseen targets each, 2,048 targets overall. Use the first observed pulse to choose the next. Test two and four pulses, keeping duration, squared torque integral, first action, sensors and target draws paired. Keep all test properties and forecast outcomes hidden until all choices and estimates are frozen.

## Tests and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=426e32bea3aed0a771d28b2e1f2274bd0b0b49c2
OUT=runs/063-adaptive-probes
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/carry-tmp || exit 1
export TMPDIR="$PWD/runs/carry-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_carry*.py' -v || exit 1
.venv/bin/python binary/carry_experiment.py --study 063 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 17 passing tests including CUDA with no skips. Require ready status, RTX 4090, pinned commit, suite digest `8240b8a8b8966b4e09ed5f658fbd294d0612afb078ba590e4f1b68bac7bc1caf`, fixture digest `4547dc215323f9e54a059c14ad5b1444e0aa650f7824c60860a9a0ba7a9c9486` and all 1,124,112 integer costs identical on CPU and CUDA. Smoke base 16199800, timing base 16199900. Use the measured estimate to check time and memory before starting the scored stage.

## Run and check

~~~sh
.venv/bin/python binary/carry_experiment.py --study 063 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/carry_experiment.py --study 063 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/carry_audit.py --commit "$CODE" --out "$OUT" || exit 1
~~~

Reserve 16200000 + 100j for j = 0 through 15. No tuning on scored blocks. Recompute all 78 score totals and 62 paired comparisons. Host replays only block zero including the model. Require exact discrete model values and fixture hashes, at most 0.00001 per exported float and at most one percentage point difference per sampled score. Report any discrepancies. Leave block 7 for a separate peer review. The audit verifies all outcome strings from checkpoints. No earlier study replays.

After two pulses require gains in joint identification over yoked, fixed and random schedules, each exceeding two paired standard errors. A loss beyond two is adverse. Report weaker or null effects, all four-pulse results, individual properties, held-out forecasts, fixed continuous estimates and both five-point margins for the two-vs-four budget test. Verify each yoked sequence is the preceding target's full adaptive sequence with wraparound. Use paired differences across 16 independent blocks. Show differences with one standard error and classify each as supported, adverse or inconclusive under the plan. No multiple-testing adjustment.

## Limits and return

Rough estimate 3–15 minutes with review, simulation and probe choice on CPU, library ranking on CUDA. Use the runner's 2 GiB CUDA allocator cap, 14 GiB host guard, 25-minute watchdog, per-block checkpoints and partial summaries. Expect under 1 GB local storage. Shared maxima 20 GiB GPU, 16 GiB host, 20 GB disk. Stop when finished or before 90 minutes from smoke including review. Stop this job on a failed check, missing lock, resource violation, excessive estimate or error. Report the reason, stage and any partial results. No automatic retries. Only owner-directed recovery of a full stage on the original checkout, plan and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json and evidence.json when available under results/063-adaptive-probes/ on binary-causal-spectrum. Include compute and elapsed times, peak memory, software versions and verification. Keep report under 64 KiB and public files together under 1 MiB. Exclude logs, checkpoints, credentials and personal paths.
