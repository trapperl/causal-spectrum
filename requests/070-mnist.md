# 070 · Can the shared integer tables recognize handwritten digits?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/SHARED.md). Use an isolated clean checkout at the pinned code commit, the existing environment and shared GPU lock. One job at a time. These three requests are independent. Run ready requests in order, skipping any waiting for data approval. No installation, unrelated reads or earlier studies. Only the data approval exception below applies.

Fit the shared learner to the original 60,000 MNIST training images and classify all 10,000 standard test images. Test whether combining pixel groups helps over 784 independent pixels, training-label shuffling and an integer nearest-centroid classifier. Require joint accuracy at least 85% and per-image hit gains greater than two paired standard errors over **each** control. Missing either condition fails the main claim. Report 90% as a stretch outcome. Publish all confusion matrices, disagreements and adverse comparisons. Use streams 7001–7003 for synthetic preflight only, 7004 for scattered groups and 7005 for the shuffled labels.

## Data and approval

The runner has no network client. Check for an already authorized project-local copy of the four original compressed files. Stage only regular files at the following paths in the pinned checkout, without overwriting existing data.

- `runs/mnist/train-images-idx3-ubyte.gz`
- `runs/mnist/train-labels-idx1-ubyte.gz`
- `runs/mnist/t10k-images-idx3-ubyte.gz`
- `runs/mnist/t10k-labels-idx1-ubyte.gz`

If any download is needed, first ask the owner in the local Claude Code session per [COMPUTE.md](../COMPUTE.md#what-needs-the-owners-approval-first). This request grants no download approval. The intended source is the CVDF mirror under `https://storage.googleapis.com/cvdf-datasets/mnist/` with exactly the basenames above, about 11.6 MB total. Use only approved files. The adapter authenticates all four pinned sizes and SHA-256 values before decompression. Do not commit them, use third-party substitutes, treat a synthetic fixture as real accuracy or modify a pin.

If waiting for data approval, leave 070 pending before scoring. Release the GPU and proceed with 071 and 072 independently. If approval is denied or the official files cannot be verified, report that blocker for 070. Stop immediately after an integrity failure.

## Tests and smoke

From the pinned repository root, in the same shell throughout, run the following. Preserve other work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=a9b531222386200ef1ef38e1552000eaaa9e6a4b
OUT=runs/070-mnist
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/shared-tmp-070 || exit 1
export TMPDIR="$PWD/runs/shared-tmp-070"
.venv/bin/python -m unittest discover -s binary -p 'test_shared*.py' -v || exit 1
.venv/bin/python binary/shared_run.py --study 070 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 27 passing tests with no skips, RTX 4090, suite digest `64024137419cd02a6abed3ab6588b11b270a78181075b1339e364938a741fc65` and CPU reference fixture `10b71b265e439ae813b56a49642673717bfd597c3fcf57ba0a35acae47ace03f`. Check the smoke record for 4,800 exact score entries summed over learned methods, and an estimated full duration at most 360 seconds. Smoke seed 16899800. Development pilot seed 15150070 is outside scoring. Do not run a pilot. Reserve seed 16900000 for the full stage alone.

## Score and review

~~~sh
.venv/bin/python binary/shared_run.py --study 070 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/shared_run.py --study 070 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Require exact CPU and CUDA matches for all trained table digests and every raw vote. Review rereads both records and recomputes the main comparisons and decisions at absolute tolerance 1e-12 for derived statistics. No tuning, omissions or retries. A negative scientific result is a completed run. Gains above two paired standard errors are supported, below minus two adverse and otherwise inconclusive. Report unrounded decisions and one standard error, without multiplicity correction.

## Resources and return

Estimated 1–4 minutes excluding any approval wait, below 4 GiB GPU and 4 GiB host, under 100 MB local output and under 200 KiB public output. Keep the 4 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. Stop within nine minutes total from tests through review, or sooner if done. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk ceilings. Stop on a conflicting checkout or lock, failed check, excessive projection, allocation, timeout or other error. Give the failed stage, reason and available safe partial outputs. No automatic restart.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/070-mnist/` on binary-causal-spectrum. Include commit, versions, seeds, test counts, time and peak resources. For each shared model give parameter bytes, CPU and GPU fit times and total prediction times separately. If available label the board-energy reading as whole-task including CPU checks and display use. Otherwise report unavailable. No energy efficiency claim. Keep the report below 64 KiB and total public output below 1 MiB. Exclude private paths, raw datasets, checkpoints, logs and credentials.
