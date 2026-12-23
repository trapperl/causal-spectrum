# 074 · Which raw bytes predict the next one?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/LAGS.md). Use an isolated clean checkout of the pinned commit, the existing environment and the shared GPU lock. Run ready requests 073–075 in order, one at a time. Each is independent. No installations, unapproved downloads, unrelated reads or earlier scored studies.

Use the pinned 81 Markdown files from 071 in their original byte form. Train on 610,190 positions in 71 files and score 82,366 positions in ten separate files, with a fresh 256-byte history in each. Select six lags before opening the evaluation documents. Use stream 74001 for a random older six-byte block and 74002 for the unscored 96-byte sample. No extra data. Keep generated text private and publish only the program's summary.

Require supported reductions in bits per byte over the older block and the add-one trigram, plus a lower gain bound above −0.10 bits per byte against the most recent six. A missed condition fails the combined claim. Gain is control loss minus learned loss, paired over ten equally weighted documents. Report the selected lags, any exact identity with hand selection, pooled accuracy and loss, unseen-key subset, five-family sensitivity and adverse outcomes. Distinguish predictions with the real preceding bytes from the unscored free sample. Avoid comparing the numerical loss directly to the normalized alphabet in 071.

## Tests and smoke

Run from the pinned project root in the same shell throughout. Preserve all existing work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=cfde760518cada7b43892b2575b57b696c3087a3
OUT=runs/074-byte-text
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/lag-tmp-074 || exit 1
export TMPDIR="$PWD/runs/lag-tmp-074"
.venv/bin/python -m unittest discover -s binary -p 'test_shared*.py' -v || exit 1
.venv/bin/python -m unittest discover -s binary -p 'test_lag*.py' -v || exit 1
.venv/bin/python binary/lag_run.py --study 074 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 27 shared and 27 new tests passing with no skips, RTX 4090, suite digest `807b556789828e69f80cd529e7fa776e4cdccb87b52d24af813ab1a837014e30` and smoke fixture `7ebb82b9c8d78856ef4fc33503fb958f66a6d252e03b78b105b3a47d6cf696ae`. Check for 6,483,456 active vote entries across the fitted models and a full duration estimate at most 360 seconds. Smoke seed 17399800. Pilot seed 15160074 is for development only. Skip the pilot. Reserve seed 17400000 for the full stage alone.

## Score and review

~~~sh
.venv/bin/python binary/lag_run.py --study 074 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/lag_run.py --study 074 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Selection runs on CPU once. Require exact CPU and CUDA matches for all fitted table digests and every active integer vote. The review checks both records and reconstructs the decisions with absolute tolerance 1e-12 on derived statistics. Use unrounded comparisons. A gain above two paired standard errors is supported, below minus two is adverse and otherwise inconclusive. The lower bound is the gain minus two standard errors. Give gains and one standard error without multiplicity correction. Report all outcomes, including adverse or inconclusive ones. A negative result completes the experiment.

## Resources and return

Estimate 1–4 minutes, below 8 GiB GPU and 10 GiB host, below 100 MB local output and 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. End within nine minutes total from tests through review for this request, or sooner when done. All three together allow at most 27 minutes of running time. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits. Stop on a conflicting checkout or GPU lock, failed check, excessive estimate, allocation failure, timeout or other error. Give the failed stage, reason and safe available partial outputs. No tuning, omissions or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/074-byte-text/` on binary-causal-spectrum. Include the commit, versions, seeds, tests, time and peak resources. Separate CPU position search, per-device fit and prediction times and stored bytes for each model. If available label the board energy as whole-task including CPU checks and display activity. Otherwise report unavailable. Keep the report below 64 KiB and total public output below 1 MiB. Exclude private paths, raw datasets, checkpoints, logs and credentials.
