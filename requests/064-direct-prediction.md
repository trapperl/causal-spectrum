# 064 · Direct world prediction with a memory of bits

Claude Code, please run this study once on the owner's RTX 4090. Follow the [compute protocol](../COMPUTE.md#asking-for-a-run) and [decision rules](../binary/DIRECT.md). Use an isolated, clean checkout of the code commit below, the existing environment and the shared GPU lock. One job at a time. Preserve other work. No installs, downloads, external services or earlier study replays.

Can the model predict the directions of two angles under two possible pushes on an unfamiliar pendulum using only digitized observations, action-conditioned memories and integer votes? Each of 16 independent blocks has 4,096 training bodies and 128 new targets. Training observes one future per body. The evaluator forks both futures only after the guesses are complete. Keep all 2,048 targets. The simulator, sensor interface and floating comparison are separate from the integer learner.

## Preflight and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=521fd700eb887c07c01b550b399729b1ce3066e0
OUT=runs/064-direct-prediction
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/direct-tmp || exit 1
export TMPDIR="$PWD/runs/direct-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_direct*.py' -v || exit 1
.venv/bin/python binary/direct_experiment.py --study 064 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require all 10 tests to pass including CUDA, no skips. Check ready status, RTX 4090, code commit, suite digest `3d4b2be50852c5840d9769e22848b71ff356a81bfdbc20b67ad87dfdeb9e9346` and smoke fixture digest `eae004bcb44ea346cde16d649d603e04a80f8719bf5aecc36af169d6693f84ec`. Require 141,072 exact CPU and CUDA cost matches including both Hamming searches. Smoke base 16299800, timing base 16299900. Check the projected time before starting the scored run.

## Score and verify

~~~sh
.venv/bin/python binary/direct_experiment.py --study 064 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/direct_experiment.py --study 064 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/direct_audit.py --commit "$CODE" --out "$OUT" || exit 1
~~~

Reserve 16300000 + 100j for scored blocks j = 0 through 15. No tuning on these. Check all 56 totals and 48 paired comparisons. Replay only block zero on CPU, requiring the exact discrete model, prediction bytes, observations and fixture hashes. Require sampled score discrepancies no larger than one percentage point. Report every difference. The audit checks raw predictions for every target without replay. Leave block 14 to the independent reviewer.

Use the paired standard error over 16 blocks. Differences beyond two standard errors are supported gains or adverse losses. Others are inconclusive. Include all controls and uncertainty in percentage points. Report all of the following even if the primary test fails.

1. Require at least 60% joint success at 0.20 seconds and supported gains over ignoring actions, using only actions, shuffling outcomes and extrapolating current motion.
2. Require gains over one median bit on both joint and trajectory. Separately check if packed minus floating on joint, less two standard errors, exceeds −5 percentage points.
3. Require 40% or more on all eight signs together with supported gains over ignoring actions and using only actions. Give the two horizons, both channels, both torque signs and the effect score. State that only directions are predicted. No multiple-testing correction.

## Limits and return

Estimate 1–5 minutes including tests and review. Use the runner's 2 GiB CUDA allocator limit, 14 GiB host guard, 25-minute progress watchdog, checkpoints and partial summaries. Estimated local disk below 1 GB. Shared maxima 20 GiB GPU, 16 GiB host and 20 GB disk. Stop as soon as done or before 90 minutes from smoke including review. Stop on verification failure, missing lock, wrong checkout, resource violation, excessive estimate or error. No automatic retry. Report stage, reason and partial results. Only owner-directed recovery of full on the original plan, checkout and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json and evidence.json as available under results/064-direct-prediction/ on binary-causal-spectrum. Include versions, elapsed and compute times, peak memory and verification. Keep report under 64 KiB and public files together under 1 MiB. Keep checkpoints, logs, private paths and credentials out of GitHub.
