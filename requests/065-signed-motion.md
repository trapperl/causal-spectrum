# 065 · How far will each joint move under each push?

Claude Code, please run this study once on the owner's RTX 4090. Follow the [compute protocol](../COMPUTE.md#asking-for-a-run) and [decision rules](../binary/TRAVEL.md#decisions-fixed-before-scoring). Use an isolated, clean checkout of the pinned code, the existing environment and the shared GPU lock. One job at a time. Preserve other work. No installs, downloads, external services or earlier study replays.

The integer learner predicts signed joint displacements in milliradians under two possible pushes. Does this improve on the same directions with typical magnitudes? Does it also predict differences between pushes better than a shared motor response? Each of 16 independent blocks has 4,096 training bodies with one observed action each and 128 unseen targets. Save every guess before simulating either test future. Keep all 2,048 targets.

## Preflight and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=87f1c2f80cb534d0751c5b2c9e00933363729ed5
OUT=runs/065-signed-motion
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/travel-tmp || exit 1
export TMPDIR="$PWD/runs/travel-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_travel*.py' -v || exit 1
.venv/bin/python binary/travel_experiment.py --study 065 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require all 14 tests to pass with CUDA and no skips. Require ready status, RTX 4090, pinned commit, suite digest `e740602eb98da3134df20750641144fd7cd2829997c01f0e848b14e3ba9ac1fd` and smoke fixture digest `f71c529c867871a34f3d9208db3afe3e1dcb1aabcb1aff9805084e9d192767a1`. Require exact CPU and CUDA agreement on 141,072 integer costs across the shared fixture and both searches. Smoke base 16399800, timing base 16399900. Check projected time before scoring.

## Score and verify

~~~sh
.venv/bin/python binary/travel_experiment.py --study 065 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/travel_experiment.py --study 065 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/travel_audit.py --commit "$CODE" --out "$OUT" || exit 1
~~~

Reserve 16400000 + 100j for scored blocks j = 0 through 15. No tuning or exclusions. Recompute all 45 totals and 40 paired rate comparisons. Replay only block zero on CPU. Require exact fixture hashes, discrete model, prediction bytes and observations. Require at most 0.00001 error per exported float and at most one percentage point discrepancy per sampled score. Report every difference. The audit checks all predictions, signs, control identities and four error tables from checkpoints without replay. Leave block 6 for the independent reviewer.

## What to report

Give all nine methods, both horizons, all five success rates, the four mean absolute error tables from `evidence.json` and paired differences with one standard error. Use milliradians for errors and percentage points for rates. Error gain is control error minus packed error. Rate gain is packed rate minus control rate. A gain above two paired standard errors is supported, a loss beyond two is adverse, otherwise inconclusive. Use unrounded values and disclose all losses. No multiple-testing correction.

1. At 0.20 s require at least 20% lower mean absolute error versus direction_only and supported gains over direction_only, action_only, no_action, shuffled and inertia. Require at least half of bodies within 100 mrad on all four forecasts.
2. Separately test for supported 0.20 s gains over fixed_gap on both gap and displacement error. If either fails, withhold any claim of improved prediction of body-specific motor response. The fixed_gap and action_only gap errors coincide by design, as do packed and direction_only signs.
3. Test for a supported 0.20 s error gain over one bit per reading. Test whether the error gain over floating less two standard errors exceeds −5 mrad. Report both comparisons separately.
4. At 0.50 s require supported error gains over direction_only, action_only and no_action. Include the later gap, fixed_gap and floating comparisons even if earlier tests fail.

## Limits and return

Estimate 1–5 minutes including tests and review, below 2 GiB reserved GPU memory, below 2 GiB host memory and under 1 GB local disk. Enforce the runner's 2 GiB CUDA allocator limit, 14 GiB host guard, 25-minute progress watchdog, checkpoints and partial summaries. Shared maxima 20 GiB GPU, 16 GiB host and 20 GB disk. Finish as soon as done or stop before 90 minutes from smoke including review. Stop on verification failure, missing lock, wrong checkout, resource violation, excessive estimate or error. No automatic retry. Report stage, reason and partial results. Only owner-directed recovery of full on the original checkout, plan and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json and evidence.json as available under results/065-signed-motion/ on binary-causal-spectrum. Include versions, elapsed and compute times, peak memory and verification. Estimate about 0.6 MiB public output. Keep report under 64 KiB and public files together under 1 MiB. Exclude checkpoints, private paths, logs and credentials.
