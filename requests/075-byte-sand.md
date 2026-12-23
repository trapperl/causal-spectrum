# 075 · Can one model follow changing commands for 32 steps?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/LAGS.md). Use an isolated clean checkout of the pinned commit, the existing environment and the shared GPU lock. Run ready requests 073–075 in order, one at a time. Each is independent. No installations, unapproved downloads, unrelated reads or earlier scored studies.

Fit one command-conditioned model and its controls from both successors of 128 boards at 64 × 64. Select ten of 257 positions from 4,096 matched address pairs before forecasting. Use streams 75001–75005 for training, test, plans, random positions and the matched sample respectively. From 32 new boards, predict two opposite changing plans for 32 steps each, 8,388,608 target bytes per method. After the initial frame use commands and predicted frames only. Freeze all forecasts before running the reference simulator on the test plans. No repairs, wall masks, extra observations or motion rules in forecasts.

Require mean change IoU at least 0.60 and supported gains over random and persistence. Also require command selection, at least 0.75 accuracy on positions where the true futures differ and a supported gain there over the same layout without commands. A miss on either part fails the combined claim. Pair by starting board across both plans. Report the selected offsets and command rank, recovered neighbors, all hand and other comparisons, mass drift, exact paths and board-zero snapshots. No additional data or rendering required.

## Tests and smoke

Run from the pinned project root in the same shell throughout. Preserve all existing work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=cfde760518cada7b43892b2575b57b696c3087a3
OUT=runs/075-byte-sand
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/lag-tmp-075 || exit 1
export TMPDIR="$PWD/runs/lag-tmp-075"
.venv/bin/python -m unittest discover -s binary -p 'test_shared*.py' -v || exit 1
.venv/bin/python -m unittest discover -s binary -p 'test_lag*.py' -v || exit 1
.venv/bin/python binary/lag_run.py --study 075 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 27 shared and 27 new tests passing with no skips, RTX 4090, suite digest `807b556789828e69f80cd529e7fa776e4cdccb87b52d24af813ab1a837014e30` and smoke fixture `4418f1c229772b8f39f4e92307f1e7543899f5825e247b8b89e26cb55cd8525f`. Check for 3,145,728 active vote entries across the fitted models and a full duration estimate at most 360 seconds. Smoke seed 17499800. Pilot seed 15160075 is for development only. Skip the pilot. Reserve seed 17500000 for the full stage alone.

## Score and review

~~~sh
.venv/bin/python binary/lag_run.py --study 075 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/lag_run.py --study 075 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Selection runs on CPU once. Require exact CPU and CUDA matches for all fitted table digests and every active integer vote. The review checks both records and reconstructs the decisions with absolute tolerance 1e-12 on derived statistics. Use unrounded comparisons. A gain above two paired standard errors is supported, below minus two is adverse and otherwise inconclusive. The lower bound is the gain minus two standard errors. Give gains and one standard error without multiplicity correction. Report all outcomes, including adverse or inconclusive ones. A negative result completes the experiment.

## Resources and return

Estimate 2–5 minutes, below 5 GiB GPU and 6 GiB host, below 100 MB local output and 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. End within nine minutes total from tests through review for this request, or sooner when done. All three together allow at most 27 minutes of running time. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits. Stop on a conflicting checkout or GPU lock, failed check, excessive estimate, allocation failure, timeout or other error. Give the failed stage, reason and safe available partial outputs. No tuning, omissions or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/075-byte-sand/` on binary-causal-spectrum. Include the commit, versions, seeds, tests, time and peak resources. Separate CPU position search, per-device fit and prediction times and stored bytes for each model. If available label the board energy as whole-task including CPU checks and display activity. Otherwise report unavailable. Keep the report below 64 KiB and total public output below 1 MiB. Exclude private paths, raw datasets, checkpoints, logs and credentials.
