# 083 · Does a confidence adjustment improve retrieval and text prediction?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/FRONTIER.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 083–084 independently in numerical order, one at a time. Preserve existing work. No downloads, installations, unrelated reads or resubmission of earlier scored runs.

Use only the pinned project documents in `binary/shared_text.json`, `binary/scale_corpus.json` and the 22 evaluation-only JEPA files pinned in `binary/frontier_confidence.py`. No downloads. Preserve file boundaries. Decode evaluation text only after training. Smoke uses the old training pool. Do not publish document text.

Reproduce the 079 sparse base, reader and retention tables, active votes, replay prediction checks and 3,961/4,096 both-correct retrieval. Reuse 17900000 with streams 79001, 79002 and 79003 for the fixed sample, diagnostic replay and random retention control only. The main reader uses the exact 16,384 original histories with 256 candidates each. The 4× comparison adds 49,152 histories without replacement from the complement via stream 83001. Both sizes have the same possible key set. Check every original reader and writer score against integer count reconstruction. Compare the old and lower Wilson ranks (z = 2) with a common frozen 079 vote bonus. Report hit counts and training support for patterns 2111 and 4095, both sizes, each fitted size in bytes and CPU routing overhead.

Test 4,096 fresh pairs on stream 79002 with the new seed and again with one query letter masked using stream 83002. Report both-correct retrieval by rule, including exact-first and longest suffix. Require at least 99% clean recall with supported improvement over read, and masked paired gain minus two standard errors above −2 percentage points. Report absolute masked performance even if this bound passes. Score actual next bytes separately on the old 163,853 and new 149,109 targets. Require supported reductions in bits per byte over read and base on the new set, pairing equally across 11 report/protocol groups. All three gates are required. Use the design's pairing and report pooled accuracy and loss as well.

Report separate verdicts for wilson over suffix, wilson4 over wilson, and confidence-adjusted retention over the original, recent and random 128-position policies. Include adverse findings and control comparisons. The reader challenge scores retrieval alone. All retention variants retain the backing buffer. Expect 80,265,728 active vote entries including the two reader tables. Record CPU and CUDA fit and scoring times and the separately timed CPU routing.

## Checks, score and review

From the pinned project root, run the following block once. Require 127 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next, 20 frontier), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 600 seconds before using the reserved scoring seed. Smoke seed 18299800. Skip the development pilot, seed 15190083. Reserve seed 18300000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 836s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=1fe6ad49a162b5d1f43e6660a30b1df3a364bea6
OUT=runs/083-reader-confidence
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/frontier-tmp-083
export TMPDIR="$PWD/runs/frontier-tmp-083"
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
.venv/bin/python binary/frontier_run.py --study 083 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != '052dd81ecd43b7a14f908bb47c045bf6ab97d1cdce7a4a2139d2b245e3dceb66' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 8379392 or
        smoke['estimated_full_seconds'] > 600):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/frontier_run.py --study 083 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/frontier_run.py --study 083 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 8,379,392 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate one to four minutes, under 7 GiB of GPU and 9 GiB of host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and 690-second stage watchdog. Stop within fourteen minutes from tests through review. The two requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/083-reader-confidence/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
