# 076 · Do small training shifts help on new directions?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/SCALE-UP.md). Use an isolated clean checkout at the exact commit below, the existing environment and shared GPU lock. Run ready requests 076–078 in order, independently and one at a time. No package installations, unapproved downloads, unrelated reads or earlier scored jobs.

Keep the learned pixel groups from 073. Compare 60,000 original MNIST training examples with five exact copies of each and five views of each (original plus up, down, left and right). Test all nine views of each of 10,000 images, including four diagonal shifts held out of the augmentation. Require the same model and original and right-shifted prediction digests as 073. Freeze all answers before decoding test labels. Reuse 17300000 solely for the frozen 073 layout, including streams 7301 and 7302 and the original selector seeds. The new study seed identifies the full record. Smoke uses the synthetic IDX fixture with streams 7001–7003.

Require a gain over the original fit greater than two paired standard errors on diagonal accuracy and a clean lower gain bound above −2 percentage points. A miss on either fails. Average related views per image. Report all directions, axial, diagonal and all-nine accuracy. Compare augmentation against repetition to isolate the effect of more counts. Preserve the official labels and denominator. Mention if a gain disappears against the repetition control.

### Data

Use the authorized project-local MNIST cache from 070/073. Stage only regular files under `runs/mnist/` in the pinned checkout without overwriting existing data. The exact names are `train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz` and `t10k-labels-idx1-ubyte.gz`. The adapter authenticates compressed lengths and SHA-256 digests. Stop immediately on any integrity failure. No substitutes, linked files, changed pins or synthetic scores.

If the cache is missing, release the GPU, leave 076 pending and proceed with 077 and 078. Any new download requires separate owner approval in the local Claude Code session under [COMPUTE.md](../COMPUTE.md#what-needs-the-owners-approval-first). The intended source is `https://storage.googleapis.com/cvdf-datasets/mnist/` for these four files, about 11.6 MB. This request grants no download approval. Report the blocker if declined. Never commit the data.

## Checks before scoring

From the pinned project root, use the same shell throughout. Preserve existing work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=12bb1ea87358a23682df3862cdaee7baac484ae1
OUT=runs/076-shifted-digits
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/scale-tmp-076 || exit 1
export TMPDIR="$PWD/runs/scale-tmp-076"
for suite in shared lag scale
do
  .venv/bin/python -m unittest discover -s binary -p "test_${suite}*.py" -v || exit 1
done
.venv/bin/python binary/scale_run.py --study 076 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 79 tests passing (27 shared, 27 lag, 25 scale) with no skips, RTX 4090, suite digest `defea4e8a66061e2a687c8017884e5f8da9e89fdf498a88cfdba0a365becc8e5`, smoke fixture `fc517347605f839786a848935c41d68c7955ef456e9e6fdaa53dd60a6a5312a9`, and 270,000 active smoke vote entries across the fitted models. The projected full duration must be at most 360 seconds. Smoke seed 17599800. Pilot seed 15170076 is for development only. Skip the pilot. Reserve seed 17600000 exclusively for the scored stage.

## Score and review

~~~sh
.venv/bin/python binary/scale_run.py --study 076 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/scale_run.py --study 076 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Require exact CPU and CUDA matches for all model digests and active votes. The review checks record linkage and reconstructs comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two paired standard errors is supported, below minus two is adverse and otherwise inconclusive. The lower gain bound subtracts two standard errors. Report adverse results. A negative scientific result completes the run.

## Resources and return

Estimate 1–4 minutes excluding any data wait, below 6 GiB GPU and 8 GiB host, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. Stop within nine minutes total from tests through review, or sooner if done. The three jobs together have a 27-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on any failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe available partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/076-shifted-digits/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search separately if used, per-device fit and prediction times and stored bytes per model. If available label board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw data, checkpoints, logs, credentials and private paths.
