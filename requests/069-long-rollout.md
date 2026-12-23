# 069 · Can the rules sustain 32 steps without fresh readings?

Claude Code, please run this study once on the owner's RTX 4090 host. Use the [compute protocol](../COMPUTE.md#asking-for-a-run) and [prespecified decisions](../binary/HORIZON.md#decisions-before-scoring). Use an isolated clean checkout of the pinned code, the existing environment and shared GPU lock. Preserve other work. One job at a time, in request order. No installs, downloads, external services or reruns of previous studies. This study is independent of 068.

Repeat the history and resolution comparison over 32 steps or 2.56 seconds. After four shared commands the plans diverge into seven opposite four-command holds with at least two changes. Each of 16 blocks uses 4,096 training bodies and 16 fresh test bodies, for 256 scored bodies and 512 trajectories. Both paths count as one body. Only the refreshed diagnostic receives earlier measured states. Freeze every free forecast before simulating the test futures. Keep every body.

## Preflight and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=f5e62e558cc3d578c3ff6ad92db5ac381eebcd43
OUT=runs/069-long-rollout
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/horizon-tmp-069 || exit 1
export TMPDIR="$PWD/runs/horizon-tmp-069"
.venv/bin/python -m unittest discover -s binary -p 'test_horizon*.py' -v || exit 1
.venv/bin/python binary/horizon_experiment.py --study 069 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 20 passing tests including CUDA with no skips. Require ready status, RTX 4090, pinned commit, suite digest `2e022a55eebd493bf909a1f885b019e70ac9af5214eabfce15f04bec38ae605e` and smoke fixture digest `15cca516759387a67bb3c6dccc4e23e23b277c8522ae6fcf4cb4bee43f03f0a8`. Check exact CPU and CUDA agreement on 2,107,152 integer costs including the shared fixture. Smoke base 16799800, full-size timing base 16799900. Inspect projection before scoring.

## Score and verify

~~~sh
.venv/bin/python binary/horizon_experiment.py --study 069 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/horizon_experiment.py --study 069 --profile overnight --stage review --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/horizon_audit.py --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python -I -S binary/horizon_replay.py --out "$OUT" || exit 1
~~~

Reserve 16800000 + 100j for scored blocks j = 0 through 15. No tuning or exclusions. Check all 48 totals, 42 paired rate differences, error tables, contrasts and common-answer bound. Replay only block zero on CPU. Require matching discrete model, state digest, observations, predictions and fixture hashes. The standalone replay must reproduce all 32 paths, including rates, with 1,536 parameter bytes. Allow at most 0.00001 per exported floating field and one percentage point per sampled score. Record every discrepancy. Leave block 4 for independent review.

## Report

For all eight methods give the saved error windows in milliradians, success rates, whole paths, separate shoulder and elbow effect errors and combined effect. Report paired gains with one standard error across 16 blocks. For errors use control minus compact. For rates use compact minus control in percentage points. Gains above two standard errors support improvement, losses beyond two are adverse and others inconclusive. Use unrounded values. No multiple-testing correction. Include adverse results and failed decisions.

1. Require compact error over steps 25–32 below 100 mrad, at least 50% step 32 success and supported late-error gains over hold and no_action. For all four rule variants, give counts that stayed within tolerance through steps 8, 16, 24 and 32 from contrasts.whole_path_through. Distinguish these from single-step success.
2. Report paired growth in error from steps 5–8 to steps 25–32 within each rule. Report the penalty versus refreshed, separate history and resolution gains and the paired interaction. Keep the refreshed diagnostic separate from free runs.
3. Require a supported step 32 error gain below the common-answer floor and final effect gain over no_action. For a claim of improved response on both joints require supported shoulder and elbow gains individually over fixed_gap. Give the common-answer pass ceiling. Preserve second minus first branch order for signed gaps.

## Limits and return

Estimate 1–5 minutes including tests and review. Expect below 2 GiB each GPU and host memory and under 1 GB local disk. Enforce the runner's 2 GiB CUDA allocator limit, 14 GiB host guard, 25-minute progress watchdog, checkpoints and partial summaries. Shared maxima 20 GiB GPU, 16 GiB host and 20 GB disk. Finish as soon as done or stop before 90 minutes from smoke including review. Stop on verification failure, missing lock, wrong checkout, resource violation, excessive estimate or error. No automatic retries. Report stage, reason and partial results. Only owner-directed recovery of full on the original plan, checkout and deadline may use --resume.

Return screened report.md, smoke.json, summary.json, model.json and evidence.json as available under results/069-long-rollout/ on binary-causal-spectrum. Include versions, elapsed and compute times, peak memory and verification. Estimate about 0.85 MiB public output. Keep report under 64 KiB, evidence at most 800 KiB and public files together below 1 MiB. Exclude private paths, checkpoints, logs and credentials.
