# 082 · Does the 078 rule hold up for 128 steps on larger boards?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/NEXT.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 079–082 independently in numerical order, one at a time. Preserve existing work. No package installations, unapproved downloads, unrelated reads or earlier scored runs.

Reuse 17800000 only for the frozen 078 fit on 256 boards of side 64 with streams 75001 and 75005. Require the published addresses and model digest. Compile all 59,049 ternary tuples through the predictor, comparing 177,147 active vote entries. Freeze this one table. Generate 12 new boards per side (64, 128, 256) with stream 82001 plus the side. Use complementary command sequences in four-step blocks from stream 82002. Predict 128 steps entirely from prior forecasts. Require exact CPU and CUDA equality for all 515,899,392 simulated forecast cells across learned paths. Freeze all paths before reference simulation.

Compare supplied stride conversion to unchanged offsets on wider boards and to copying the initial frame everywhere. No correction or conservation repair. At side 256 require mean change IoU at least 0.80 across the rollout with supported gains over both controls, final change IoU at least 0.75, overall accuracy at least 75% where true branches differ, and final mean absolute relative mass error at most 10%. Require every gate. Pair by starting board.

Report per-size results at steps 1, 8, 32, 64 and 128 and across the trajectory. Include active fractions and exact transition IoU to reveal settling. Keep undefined metrics explicit. Report stride conversion as supplied geometry, lookup bytes, CPU and CUDA rollout times and the predetermined crops in the summary.

## Checks, score and review

From the pinned project root, run the following block once. Require 107 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 300 seconds before using the reserved scoring seed. Smoke seed 18199800. Skip the development pilot, seed 15180082. Reserve seed 18200000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 416s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=5b2699375d326ecc56f8c456fe53cfe3c7ec710e
OUT=runs/082-long-sand
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/next-tmp-082
export TMPDIR="$PWD/runs/next-tmp-082"
PYTHONPATH=binary .venv/bin/python - <<'TESTS'
import unittest
import next_run
if next_run.suite_hash() != 'b27d7d22a5ab2e4d8c0f44ded387f79436a66fec988447f2a0b189792bb10440':
    raise SystemExit('Unexpected suite')
for name, count in [('shared',27),('lag',27),('scale',25),('next',28)]:
    suite = unittest.TestLoader().discover('binary', pattern='test_'+name+'*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != count or result.skipped or not result.wasSuccessful():
        raise SystemExit('Test failure, skip or wrong count')
TESTS
.venv/bin/python binary/next_run.py --study 082 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != '3258b9af740a5ceff1bffbde5c811c51490f1d7d5775c80d88c9839018040306' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 177147 or
        smoke['estimated_full_seconds'] > 300):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/next_run.py --study 082 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/next_run.py --study 082 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 177,147 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate one to three minutes, under 5 GiB of GPU and 6 GiB of host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and six-minute stage watchdog. Stop within seven minutes from tests through review. The four requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/082-long-sand/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
