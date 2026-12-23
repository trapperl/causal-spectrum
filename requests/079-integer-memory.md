# 079 · Does learned retrieval improve next-byte prediction?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/NEXT.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 079–082 independently in numerical order, one at a time. Preserve existing work. No package installations, unapproved downloads, unrelated reads or earlier scored runs.

Use only the repository documents pinned by `binary/shared_text.json` and `binary/scale_corpus.json`. Rebuild 077 p100 on 3,567,005 examples from 294 files. Require matching model and vote digests, 104,078 correct on 163,853 test bytes and 1.8497105503318705 bits per byte within 1e-12. Use the previous 256 true bytes within the same file. Smoke uses only the original training pool.

Fit the reader on 16,384 sampled training histories × 256 candidate bytes (stream 79001). Train the retention table on future trigram recurrence in training files only. Compare the complete reader, an address shifted by 128, a fixed suffix rule using the same boost, and three policies that allow 128 addresses each. Use stream 79003 for random positions. Evaluate 4,096 synthetic query pairs on stream 79002. The retrieval challenge scores addresses and digits even when the reader contributes zero bonus.

Require at least 80% both-correct retrieval with zero both-correct for the recent half. Require supported bits-per-byte improvements for the full reader over both 077 and wrong address, and for learned retention over both recent and random retention. Pair equally by test file. Require all three gates for a combined pass. Report all contrasts including the fixed suffix control, pooled loss and accuracy, boosted and distant counts, and probe results for each policy. Distinguish lookup success from end-to-end text improvement. Report CPU routing time, 557,056 extra bytes for the compiled lookups and the still-required backing window. No text excerpts. Expect 42,085,632 active vote comparisons.

## Checks, score and review

From the pinned project root, run the following block once. Require 107 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 300 seconds before using the reserved scoring seed. Smoke seed 17899800. Skip the development pilot, seed 15180079. Reserve seed 17900000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 416s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=5b2699375d326ecc56f8c456fe53cfe3c7ec710e
OUT=runs/079-integer-memory
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/next-tmp-079
export TMPDIR="$PWD/runs/next-tmp-079"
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
.venv/bin/python binary/next_run.py --study 079 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != 'af7a0695023ff893ea62a510c85408494045fd3a86edb44ccccdab7b6ee45d96' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 8371200 or
        smoke['estimated_full_seconds'] > 300):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/next_run.py --study 079 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/next_run.py --study 079 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 8,371,200 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate one to three minutes, under 5 GiB of GPU and 6 GiB of host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and six-minute stage watchdog. Stop within seven minutes from tests through review. The four requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/079-integer-memory/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
