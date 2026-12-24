# 084 · Can one observation guide 128 steps in a continuously flowing world?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/FRONTIER.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 083–084 independently in numerical order, one at a time. Preserve existing work. No downloads, installations, unrelated reads or resubmission of earlier scored runs.

Use only project-generated sand worlds. Rebuild 081 once with 18100000, streams 75001 and 75005, on 128 labeled 64 × 64 boards. Require its exact ten selected positions and trained model digest. Infer the episode material among normal, reversed and vertical-only from a single probe (streams 84001 and 84002). Retain only the inferred byte across reset. Compile all 177,147 ternary inputs from the predictor and apply 082's supplied stride adjustment.

Score 24 fresh 128 × 128 boards from stream 84003 matched across all three materials and plans 00, 11, 01, 10, holding each bit for 64 steps. Use the same precommitted rain schedule (84004) on every matched branch. Row 1 receives grains at scheduled sites and row 126 drains before the update. Supply the events to each path on its own state, with no other corrections. Freeze all paths and plan choices for both mirrored targets before simulating any evaluation future. Require equal CPU and CUDA votes on 1,416,177 entries including the observations and byte equality on all 603,979,776 rollout cells.

Exclude directly edited rows and rim from activity, transition IoU and divergent terminal scores. Require mean true activity of at least 5% in each quarter, final-quarter exact transition IoU of at least 0.70 with supported gains over blind and exchanged memory, and at most 10% each for mean relative mass error and imbalance against actual net edits. Verify exact true mass balance. Report activity by material and movement scores by quarter. Use independent starting boards as paired units.

Also require identification of at least 90%, terminal accuracy on law-dependent cells of at least 80% with supported gains over blind and exchanged memory, and supported grain gains over blind, exchanged and uniform with at least 60% of the mean-to-oracle gain. Require all six gates. Report raw grains per material, the known and hindsight references, ambiguity, confusion, both mass metrics, separate rollout times and 177,147 lookup bytes. Explicitly identify the supplied geometry, labeled training laws, known forcing and fixed plan menu. The 082 settled-board endpoint uses a different scene and time window.

## Checks, score and review

From the pinned project root, run the following block once. Require 127 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next, 20 frontier), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 600 seconds before using the reserved scoring seed. Smoke seed 18399800. Skip the development pilot, seed 15190084. Reserve seed 18400000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 836s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=1fe6ad49a162b5d1f43e6660a30b1df3a364bea6
OUT=runs/084-continuous-flow
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/frontier-tmp-084
export TMPDIR="$PWD/runs/frontier-tmp-084"
PYTHONPATH=binary .venv/bin/python - <<'TESTS'
import unittest
import frontier_run
if frontier_run.suite_hash() != '49ae847bfa5655292e4e824ef67437d62feb1e99f1c23b311a31dfef75103236':
    raise SystemExit('Unexpected suite')
for name, count in [('shared',27),('lag',27),('scale',25),('next',28),('frontier',20)]:
    suite = unittest.TestLoader().discover('binary', pattern='test_'+name+'*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != count or result.skipped or not result.wasSuccessful():
        raise SystemExit('Test failure, skip or wrong count')
TESTS
.venv/bin/python binary/frontier_run.py --study 084 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != '0ec33b0e00e227d13638c4034e766753baffeb6dce2f650963b40bcc644d2ec0' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 752625 or
        smoke['estimated_full_seconds'] > 600):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/frontier_run.py --study 084 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/frontier_run.py --study 084 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 752,625 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate one to three minutes, under 4 GiB of GPU and 6 GiB of host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and 690-second stage watchdog. Stop within fourteen minutes from tests through review. The two requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/084-continuous-flow/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
