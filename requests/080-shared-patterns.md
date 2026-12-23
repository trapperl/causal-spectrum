# 080 · Do shared visual patterns travel better than separate ones?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/NEXT.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 079–082 independently in numerical order, one at a time. Preserve existing work. No package installations, unapproved downloads, unrelated reads or earlier scored runs.

Train only on the 60,000 original MNIST images. Compare 25 shared local tables with separate position keys using exactly the same four sampling grids and vote weights. Use 17300000 solely to reconstruct 073, including its streams 7301 and 7302 and selector offsets 1–128. Require the original model digest and clean and right-one prediction digests. The new full seed identifies this deterministic study. Smoke uses synthetic IDX streams 7001–7003. Freeze all eleven views of all 10,000 test images for all methods before decoding test labels.

Require a supported paired improvement over untied on the mean of the four axial two-pixel shifts, a clean gain less two standard errors above −3 percentage points and strictly fewer stored bytes. Require all three. Pair by original image. Report every view, the one-pixel and shear averages and all-eleven accuracy, plus comparisons to 073. Explain the supplied sampling grid and the alignment of the primary shifts with it. Expect 9,900,000 active vote comparisons.

### Data

Use the authorized project-local MNIST cache from 070/073/076. Stage only regular files under `runs/mnist/` in the pinned checkout without overwriting existing data. The exact names are `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz`. The adapter authenticates compressed lengths and SHA-256 digests. Stop immediately on any integrity failure. No substitutes, linked files, changed pins or synthetic scores.

If the cache is missing, release the GPU, leave 080 pending and continue other ready requests in this batch. Any new download requires separate owner approval in the local Claude Code session under [COMPUTE.md](../COMPUTE.md#what-needs-the-owners-approval-first). The intended source is `https://storage.googleapis.com/cvdf-datasets/mnist/` for these four files, about 11.6 MB. This request grants no download approval. Report the blocker if declined. Never commit the data.

## Checks, score and review

From the pinned project root, run the following block once. Require 107 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 300 seconds before using the reserved scoring seed. Smoke seed 17999800. Skip the development pilot, seed 15180080. Reserve seed 18000000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 416s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=5b2699375d326ecc56f8c456fe53cfe3c7ec710e
OUT=runs/080-shared-patterns
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/next-tmp-080
export TMPDIR="$PWD/runs/next-tmp-080"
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
.venv/bin/python binary/next_run.py --study 080 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != '692a85120f3475879dec635e2d0125795c41a12e44329006b5abb0fbcdd5af85' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 990000 or
        smoke['estimated_full_seconds'] > 300):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/next_run.py --study 080 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/next_run.py --study 080 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 990,000 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate one to three minutes, under 4 GiB of GPU and 5 GiB of host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and six-minute stage watchdog. Stop within seven minutes from tests through review. The four requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/080-shared-patterns/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
