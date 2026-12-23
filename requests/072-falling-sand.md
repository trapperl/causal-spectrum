# 072 · Can the same learner run a larger falling-sand world?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/SHARED.md). Use an isolated clean checkout at the pinned code commit, the existing environment and shared GPU lock. One job at a time. These three requests are independent. Run ready requests in order, skipping any waiting for data approval. No installation, unrelated reads or earlier studies. No downloads or external data.

Fit on the same 576 initial 16 × 16 boards under each of two opposite drift laws, with one successor per board per law. Forecast 24 steps on 16 fresh 64 × 64 boards using only predicted frames beyond step zero. Keep all boards. Each forecast method emits 1,572,864 cell predictions. Use streams 72001 for training, 72002 for test and 72003 for label shuffling. Freeze the forecasts before simulating either test future. No motion helpers, repairs, wall masks or true intermediate observations in prediction.

Require mean change IoU at least 0.60 with each law's matching model, plus supported gains on the right world over singleton, shuffled and persistence. Separately require each matching model to beat the other model on its own world. A pass requires both motion and law specificity. Missing any condition counts against the combined claim. Use paired differences over boards. Report both swap directions, mistakes where laws differ, grain-count drift, accuracy on changes, final-frame change IoU, exact full sequences and adverse results. Include board zero by index. The exploratory byte pilot in the design is separate, do not run it or fold it into 072.

## Tests and smoke

From the pinned repository root, in the same shell throughout, run the following. Preserve other work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=a9b531222386200ef1ef38e1552000eaaa9e6a4b
OUT=runs/072-falling-sand
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/shared-tmp-072 || exit 1
export TMPDIR="$PWD/runs/shared-tmp-072"
.venv/bin/python -m unittest discover -s binary -p 'test_shared*.py' -v || exit 1
.venv/bin/python binary/shared_run.py --study 072 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 27 passing tests with no skips, RTX 4090, suite digest `64024137419cd02a6abed3ab6588b11b270a78181075b1339e364938a741fc65` and CPU reference fixture `d8fc0ce54eb41670508844476876e2de9ee5e463673f8bd9fc43448eb2e07dad`. Check the smoke record for 110,592 exact score entries summed over learned methods, and an estimated full duration at most 360 seconds. Smoke seed 17099800. Development pilot seed 15150072 is outside scoring. Do not run a pilot. Reserve seed 17100000 for the full stage alone.

## Score and review

~~~sh
.venv/bin/python binary/shared_run.py --study 072 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/shared_run.py --study 072 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Require exact CPU and CUDA matches for all trained table digests and every raw vote. Review rereads both records and recomputes the main comparisons and decisions at absolute tolerance 1e-12 for derived statistics. No tuning, omissions or retries. A negative scientific result is a completed run. Gains above two paired standard errors are supported, below minus two adverse and otherwise inconclusive. Report unrounded decisions and one standard error, without multiplicity correction.

## Resources and return

Estimated 1–3 minutes, below 4 GiB GPU and 4 GiB host, under 100 MB local output and under 200 KiB public output. Keep the 4 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. Stop within nine minutes total from tests through review, or sooner if done. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk ceilings. Stop on a conflicting checkout or lock, failed check, excessive projection, allocation, timeout or other error. Give the failed stage, reason and available safe partial outputs. No automatic restart.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/072-falling-sand/` on binary-causal-spectrum. Include commit, versions, seeds, test counts, time and peak resources. For each shared model give parameter bytes, CPU and GPU fit times and total prediction times separately. If available label the board-energy reading as whole-task including CPU checks and display use. Otherwise report unavailable. No energy efficiency claim. Keep the report below 64 KiB and total public output below 1 MiB. Exclude private paths, raw datasets, checkpoints, logs and credentials.
