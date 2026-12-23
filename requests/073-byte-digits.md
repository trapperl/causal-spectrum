# 073 · Can the learner choose its own pixels?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/LAGS.md). Use an isolated clean checkout of the pinned commit, the existing environment and the shared GPU lock. Run ready requests 073–075 in order, one at a time. Each is independent. No installations, unapproved downloads, unrelated reads or earlier scored studies.

Fit 128 learned groups, 128 matched random groups and the exact 070 hand layout on 60,000 original MNIST images. Predict the label byte for all 10,000 test images and their one-pixel shifts before reading the test labels. Use 7301 for pools, 7302 for random groups and the study seed plus 1 through 128 for selection. Keep the old 16900000 layout seed solely for the 070 control. Its clean predictions must match the 070 digest.

Require at least 90% original accuracy, a supported gain over random and a lower gain bound above −3 percentage points against 070, paired by image. Missing any gate fails the combined claim. Report all methods, paired counts, shift losses, margin coverage and the review overlap with the 15 published label concerns, including for 070. Do not change any official labels, omit any test case, infer a corrected accuracy or assume a flagged case proves a model right.

## Data

Reuse the authorized project-local MNIST data from 070. Stage only regular files in the pinned checkout under `runs/mnist/` without overwriting existing data. The expected basenames are `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz`. The adapter checks compressed lengths and SHA-256 digests before decompression. No substitute, symlink, altered pin or synthetic score. Stop on any integrity failure.

If the files are missing, release the GPU and proceed independently with 074 and 075. A new download needs separate owner approval in the local Claude Code session under [COMPUTE.md](../COMPUTE.md#what-needs-the-owners-approval-first). The intended mirror is `https://storage.googleapis.com/cvdf-datasets/mnist/` for the four files above, about 11.6 MB total. This request grants no download approval. Leave 073 pending until that is settled. If declined, report the blocker. Never commit those files. The review indices are already embedded.

## Tests and smoke

Run from the pinned project root in the same shell throughout. Preserve all existing work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=cfde760518cada7b43892b2575b57b696c3087a3
OUT=runs/073-byte-digits
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/lag-tmp-073 || exit 1
export TMPDIR="$PWD/runs/lag-tmp-073"
.venv/bin/python -m unittest discover -s binary -p 'test_shared*.py' -v || exit 1
.venv/bin/python -m unittest discover -s binary -p 'test_lag*.py' -v || exit 1
.venv/bin/python binary/lag_run.py --study 073 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 27 shared and 27 new tests passing with no skips, RTX 4090, suite digest `807b556789828e69f80cd529e7fa776e4cdccb87b52d24af813ab1a837014e30` and smoke fixture `6926b2458237a1f08e1561892fa36d8e0cf80dd8075f3a34e4c790a8467ef3b5`. Check for 60,000 active vote entries across the fitted models and a full duration estimate at most 360 seconds. Smoke seed 17299800. Pilot seed 15160073 is for development only. Skip the pilot. Reserve seed 17300000 for the full stage alone.

## Score and review

~~~sh
.venv/bin/python binary/lag_run.py --study 073 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/lag_run.py --study 073 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Selection runs on CPU once. Require exact CPU and CUDA matches for all fitted table digests and every active integer vote. The review checks both records and reconstructs the decisions with absolute tolerance 1e-12 on derived statistics. Use unrounded comparisons. A gain above two paired standard errors is supported, below minus two is adverse and otherwise inconclusive. The lower bound is the gain minus two standard errors. Give gains and one standard error without multiplicity correction. Report all outcomes, including adverse or inconclusive ones. A negative result completes the experiment.

## Resources and return

Estimate 1–4 minutes, below 4 GiB GPU and 5 GiB host, below 100 MB local output and 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. End within nine minutes total from tests through review for this request, or sooner when done. All three together allow at most 27 minutes of running time. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits. Stop on a conflicting checkout or GPU lock, failed check, excessive estimate, allocation failure, timeout or other error. Give the failed stage, reason and safe available partial outputs. No tuning, omissions or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/073-byte-digits/` on binary-causal-spectrum. Include the commit, versions, seeds, tests, time and peak resources. Separate CPU position search, per-device fit and prediction times and stored bytes for each model. If available label the board energy as whole-task including CPU checks and display activity. Otherwise report unavailable. Keep the report below 64 KiB and total public output below 1 MiB. Exclude private paths, raw datasets, checkpoints, logs and credentials.
