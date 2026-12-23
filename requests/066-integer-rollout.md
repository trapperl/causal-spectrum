# 066 · Eight steps using the model's own predictions

Claude Code, please run this study once on the owner's RTX 4090. Follow the [compute protocol](../COMPUTE.md#asking-for-a-run) and [decision rules](../binary/ROLLOUT.md#decisions-fixed-before-scoring). Use an isolated clean checkout at the pinned commit, the existing environment and the shared GPU lock. One job at a time. Preserve other work. No installs, downloads, external services or previous study replays.

Can the integer model keep predicting motion after every original reading has left its input history? Learn one 80 ms transition from 4,096 training bodies in each of 16 blocks. Test 64 new bodies per block with two continuations each. After four shared predicted steps, branch into four left or four right pushes. Keep all 1,024 bodies and 2,048 trajectories. Only the refreshed diagnostic receives new observations. Report the accuracy of the free forecasts separately.

## Preflight and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=970c5054b0e0a993df5a1020b89e9ad572765113
OUT=runs/066-integer-rollout
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/rollout-tmp || exit 1
export TMPDIR="$PWD/runs/rollout-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_rollout*.py' -v || exit 1
.venv/bin/python binary/rollout_experiment.py --study 066 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require all 17 tests to pass, including CUDA, with no skips. Require ready status, RTX 4090, the pinned commit, suite digest `ba76e9178df70c0062671a02cfbcb258f4dce6f620e373d5ba74173bda84c011` and smoke fixture digest `8a7e28792125e7c05d6405dce1cc725c3ffcb3d9767b890ec409c9ca6e0178cd`. Require 2,008,848 exact CPU and CUDA cost matches including the fixture. Smoke base 16499800, timing base 16499900. Check projected time before scoring.

## Score and verify

~~~sh
.venv/bin/python binary/rollout_experiment.py --study 066 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/rollout_experiment.py --study 066 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/rollout_audit.py --commit "$CODE" --out "$OUT" || exit 1
~~~

Reserve 16500000 + 100j for scored blocks j = 0 through 15. No tuning or exclusions. Recompute all 48 totals and 42 paired rate comparisons. Each rate counts bodies, with both continuations required. Replay only block zero on CPU. Require exact fixture hashes, state digest, discrete model, observations and predictions. Allow at most 0.00001 absolute error per exported float and one percentage point discrepancy per sampled score. Record every difference. The audit checks the initial histories, paired plans, actual and predicted angles, score counts, error tables and lower bound from the checkpoints. Leave block 13 for independent review.

## What to report

Give all eight methods and mean absolute error in milliradians at all eight steps, over steps 5–8 together and on the final right-minus-left gap. Include the success rates at steps 1, 2, 4 and 8, on the whole path and on the final gap. Report paired gains and one standard error. For errors use control minus packed, for rates use packed minus control in percentage points. Use unrounded block differences. A gain above two standard errors supports improvement. A loss beyond two is adverse. Otherwise the comparison is inconclusive. No multiple-testing correction. Include every loss regardless of the primary decision.

1. Require steps 5–8 mean error below 100 mrad and supported gains over frozen, hold, inertia and no_action. Also require at least half the bodies within 100 mrad on both joints and both branches at step 8. Report whole-path success and how many passed step 8 after an earlier miss.
2. Use `evidence.json` field `blind_bound` to report the final error floor and maximum possible pass count for identical predictions on both branches. Require a supported gain below this floor and supported final gap error gains over frozen and no_action.
3. Require supported gains over fixed_gap in both steps 5–8 error and final gap error for a claim that a state-dependent motor response helped. This control follows the finding in 065.
4. Report the steps 5–8 penalty relative to refreshed. Check if the gain over floating minus two standard errors exceeds −5 mrad over steps 5–8. Distinguish the measured error curve from the 11 versus 16 search count, which alone establishes no speedup.

## Limits and return

Estimate 1–5 minutes including tests and review, below 2 GiB reserved GPU memory and 2 GiB host memory, under 1 GB local disk. Enforce the runner's 2 GiB CUDA allocator limit, 14 GiB host guard, 25-minute progress watchdog, checkpoints and partial summaries. Shared maxima 20 GiB GPU, 16 GiB host and 20 GB disk. Finish as soon as done or stop before 90 minutes from smoke including review. Stop on verification failure, missing lock, wrong checkout, resource violation, excessive estimate or error. No automatic retry. Report stage, reason and partial results. Only owner-directed recovery of full on the original plan, checkout and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json and evidence.json as available under results/066-integer-rollout/ on binary-causal-spectrum. Include versions, elapsed and compute times, peak memory and verification. Estimated public files about 0.9 MiB together. Keep report under 64 KiB, evidence under 768 KiB and total below 1 MiB. Leave checkpoints, private paths, logs and credentials out of GitHub.
