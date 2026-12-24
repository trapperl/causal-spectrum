# 086 · Can a frozen world model adapt after an unannounced change?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/EXPAND.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 085–086 independently in numerical order, one at a time. Preserve existing work. No downloads, installations, unrelated reads or resubmission of earlier scored runs.

Use only project-generated worlds. Rebuild the 081 conditional model once from seed 18100000 with streams 75001 and 75005, preserving its positions and digest. Compile 177,147 learned output bytes. Require exact CPU and CUDA agreement on 531,441 votes and all 454,164,480 forecast cells including calibration and all intermediate open forecasts.

After one calibration transition split each of 24 fresh 128 × 128 boards into changing and stable twins for 128 steps. Use 84003 and 84004 for scenery and forcing, 86001 for one random command stream shared by each matched pair and 86002 for the hidden switch schedule. No complementary action menu. Each changing world has three unpredictable switches among the same three trained laws, with minimum 16-step dwell. Keep the schedule and true material out of inference. Lock predictions before each observation and update memory only after scoring the prediction against the observed transition. Exclude the externally edited rows and rim. Use independent matched boards for every paired comparison.

Require at least 90% correct identification after one observation across 72 switches, at most 1% false switches on static twins and at least 5% activity in the last quarter. Require at least 90% law-sensitive accuracy after switches excluding the surprise steps, at least 0.90 online motion IoU including surprises and at least 0.80 motion IoU on the final transition of all eight-step forecasts combined. Each of these last three gates also needs supported gains over both frozen initial memory and blind majority. All six gates must pass.

Report performance before the change is observable, on the next step, at later ages, on stable twins and by all six change directions with event and board counts. Show recovery lag, false alarms and known-law diagnostics. Distinguish online observations from the separate uncorrected eight-step forecasts. Report blocks containing a switch separately from uninterrupted blocks, even on an overall pass. The known-law reference for a block gets only the law at issue. Include lookup bytes, per-device rollout times, the supplied geometry and rain schedule, and the limit to three familiar materials.

## Checks, score and review

From the pinned project root, run the following block once. Require 155 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next, 20 frontier, 28 expand), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 600 seconds before using the reserved scoring seed. Smoke seed 18599800. Skip the development pilot, seed 15200086. Reserve seed 18600000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 836s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=dc056b93f3f879fd122eed01771405b27d1f69bc
OUT=runs/086-switching-physics
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/expand-tmp-086
export TMPDIR="$PWD/runs/expand-tmp-086"
PYTHONPATH=binary .venv/bin/python - <<'TESTS'
import unittest
import expand_run
if expand_run.suite_hash() != '422360bfe04c15f9b5e64ff63e8e75349981ddfa2e560f76b4e039e7fc534a46':
    raise SystemExit('Unexpected suite')
for name, count in [('shared',27),('lag',27),('scale',25),('next',28),('frontier',20),('expand',28)]:
    suite = unittest.TestLoader().discover('binary', pattern='test_'+name+'*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != count or result.skipped or not result.wasSuccessful():
        raise SystemExit('Test failure, skip or wrong count')
TESTS
.venv/bin/python binary/expand_run.py --study 086 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != 'ea1fb4010d14831d7e4592dfdce44125773b513b7021198c2317878b2aa7ba96' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 531441 or
        smoke['estimated_full_seconds'] > 600):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/expand_run.py --study 086 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/expand_run.py --study 086 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 531,441 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate one to three minutes, under 4 GiB of GPU and 6 GiB of host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and 690-second stage watchdog. Stop within fourteen minutes from tests through review. The two requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/086-switching-physics/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
