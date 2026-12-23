# 081 · Can one observation change a plan after a visible reset?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/NEXT.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 079–082 independently in numerical order, one at a time. Preserve existing work. No package installations, unapproved downloads, unrelated reads or earlier scored runs.

Generate only project sand boards. Fit one conditional model on 128 training boards, both commands and three labeled materials at 64 × 64. Use streams 75001 and 75005 for boards and position selection. The material is constant across the episode. At test infer it by matching one observed step to three forecasts. Save only the inferred byte across a reset. Use streams 81001 for probes, 81002 for probe commands and 81003 for new visible boards.

On each of 48 matched boards under each material compare all eight three-block plans at 18 steps and two mirrored goals. Freeze terminal forecasts and choices before simulating any scored future. Compare inferred memory to blind pooling, exchanged memory, known material and uniform planning. Report observation confusion, terminal accuracy on law-dependent cells, raw grains by material, the hindsight best shared plan, opportunity fraction and all paired results. Use the starting board as the independent unit.

Require at least 90% identification. Require at least 80% accuracy where terminal states differ by material with supported gains over both blind and exchanged memory. Require supported grain gains over both plus uniform and at least 60% of the uniform-to-oracle gain. Require all three gates. This tests inference among trained alternatives. Expect 256,573,440 active vote comparisons including calibration.

## Checks, score and review

From the pinned project root, run the following block once. Require 107 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 300 seconds before using the reserved scoring seed. Smoke seed 18099800. Skip the development pilot, seed 15180081. Reserve seed 18100000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 416s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=5b2699375d326ecc56f8c456fe53cfe3c7ec710e
OUT=runs/081-hidden-material
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/next-tmp-081
export TMPDIR="$PWD/runs/next-tmp-081"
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
.venv/bin/python binary/next_run.py --study 081 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != '41d59b193f8e2460d991840023ab7898f68784d72c1b90be26d21a4610e223ba' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 21528576 or
        smoke['estimated_full_seconds'] > 300):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/next_run.py --study 081 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/next_run.py --study 081 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 21,528,576 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate one to three minutes, under 5 GiB each of GPU and host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and six-minute stage watchdog. Stop within seven minutes from tests through review. The four requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/081-hidden-material/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
