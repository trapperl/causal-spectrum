# 077 · Can we shrink 074 and gain accuracy as the corpus grows?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/SCALE-UP.md). Use an isolated clean checkout at the exact commit below, the existing environment and shared GPU lock. Run ready requests 076–078 in order, independently and one at a time. No package installations, unapproved downloads, unrelated reads or earlier scored jobs.

Use only the public Markdown files pinned in `binary/shared_text.json` and `binary/scale_corpus.json` in this checkout. Preserve file boundaries and holdouts. No downloads. Use the six positions learned by 074 throughout. Smoke uses only original training documents.

First reproduce the 074 fit on 610,190 examples. Check the original model digest, old held-out predictions, loss and both layouts' sizes. Require exact equality of dense and sparse votes on all 256 outputs across the 163,853 evaluation positions in the 20 original and added test documents. Stop on mismatch. Count storage including lag maps and label maps where applicable. Development predicts 149,988,917 versus 5,325,634 bytes for the original fit.

Next use stream 7701 to permute 3,567,005 eligible training rows from 294 documents. Train separate compact models on nested subsets of 1/16, 1/8, 1/4, 1/2 and all rows. Compare every size on the same held-out documents under teacher forcing.

Require at least a tenfold storage reduction on 074 and a gain greater than two paired standard errors for the full versus smallest subset on bits per byte, equally weighting 20 documents. Gain is smaller-fit loss minus larger-fit loss. Failure of either gate fails the combined claim. Give separate verdicts. Show bytes, nonzero entries, fit and voting times, accuracy and loss at all five sizes. Include adjacent changes, reversals, both document groups, the fixed unseen-history subset, and the full fit versus the 074 fit on original documents. Report training ambiguity for both endpoints in the ambiguity record. It bounds six-byte-only deterministic guesses on those training rows alone. Report speed or memory tradeoffs even when accuracy improves. Do not publish document text or interpret the result as a comparison with transformer attention.

## Checks before scoring

From the pinned project root, use the same shell throughout. Preserve existing work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=12bb1ea87358a23682df3862cdaee7baac484ae1
OUT=runs/077-sparse-bytes
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/scale-tmp-077 || exit 1
export TMPDIR="$PWD/runs/scale-tmp-077"
for suite in shared lag scale
do
  .venv/bin/python -m unittest discover -s binary -p "test_${suite}*.py" -v || exit 1
done
.venv/bin/python binary/scale_run.py --study 077 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 79 tests passing (27 shared, 27 lag, 25 scale) with no skips, RTX 4090, suite digest `defea4e8a66061e2a687c8017884e5f8da9e89fdf498a88cfdba0a365becc8e5`, smoke fixture `3409fa3647e60d779d88ab64d42380316b75c958b3aada8aa67093a97814f764`, and 53,025,244 active smoke vote entries across the fitted models. The projected full duration must be at most 360 seconds. Smoke seed 17699800. Pilot seed 15170077 is for development only. Skip the pilot. Reserve seed 17700000 exclusively for the scored stage.

## Score and review

~~~sh
.venv/bin/python binary/scale_run.py --study 077 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/scale_run.py --study 077 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Require exact CPU and CUDA matches for all model digests and active votes. The review checks record linkage and reconstructs comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two paired standard errors is supported, below minus two is adverse and otherwise inconclusive. The lower gain bound subtracts two standard errors. Report adverse results. A negative scientific result completes the run.

## Resources and return

Estimate 1–4 minutes, below 6 GiB GPU and 8 GiB host, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. Stop within nine minutes total from tests through review, or sooner if done. The three jobs together have a 27-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on any failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe available partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/077-sparse-bytes/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search separately if used, per-device fit and prediction times and stored bytes per model. If available label board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw data, checkpoints, logs, credentials and private paths.
