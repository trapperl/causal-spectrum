# 071 · Does joint context improve next-character prediction?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed design](../binary/SHARED.md). Use an isolated clean checkout at the pinned code commit, the existing environment and shared GPU lock. One job at a time. These three requests are independent. Run ready requests in order, skipping any waiting for data approval. No installation, unrelated reads or earlier studies. No downloads or external data.

Use the 81 pinned public Markdown documents in the checkout. Train on 71, reserving all ten DIRECT, TRAVEL, ROLLOUT, RULES and HORIZON design and results files for the full study. Smoke uses four different training and two development files. No test windows may cross document boundaries. Stream 7101 permutes training labels. Stream 7102 samples a short continuation conditioned on a fixed prompt after scoring. Use only the program’s normalized 27-character alphabet.

Require pooled loss below three bits per character and a supported loss reduction over **each** of singleton, shuffled, add-one unigram and add-one trigram. A missed gate counts against the claim. Use control loss minus joint loss across ten equally weighted whole documents. Report family sensitivity, overlap at 8 and 32 characters, accuracy and bits per character including novel contexts, and any adverse comparisons. Keep teacher-forced prediction distinct from free generation. Do not recover or quote suppressed text. Interpret these results only as character prediction on in-domain technical writing.

## Tests and smoke

From the pinned repository root, in the same shell throughout, run the following. Preserve other work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=a9b531222386200ef1ef38e1552000eaaa9e6a4b
OUT=runs/071-characters
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/shared-tmp-071 || exit 1
export TMPDIR="$PWD/runs/shared-tmp-071"
.venv/bin/python -m unittest discover -s binary -p 'test_shared*.py' -v || exit 1
.venv/bin/python binary/shared_run.py --study 071 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 27 passing tests with no skips, RTX 4090, suite digest `64024137419cd02a6abed3ab6588b11b270a78181075b1339e364938a741fc65` and CPU reference fixture `6fffcca243c6ff16f70310ea25b4769059e2fcf86940389d294eb1bdd4d0f4de`. Check the smoke record for 1,468,179 exact score entries summed over learned methods, and an estimated full duration at most 360 seconds. Smoke seed 16999800. Development pilot seed 15150071 is outside scoring. Do not run a pilot. Reserve seed 17000000 for the full stage alone.

## Score and review

~~~sh
.venv/bin/python binary/shared_run.py --study 071 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/shared_run.py --study 071 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Require exact CPU and CUDA matches for all trained table digests and every raw vote. Review rereads both records and recomputes the main comparisons and decisions at absolute tolerance 1e-12 for derived statistics. No tuning, omissions or retries. A negative scientific result is a completed run. Gains above two paired standard errors are supported, below minus two adverse and otherwise inconclusive. Report unrounded decisions and one standard error, without multiplicity correction.

## Resources and return

Estimated 1–3 minutes, below 4 GiB GPU and 4 GiB host, under 100 MB local output and under 200 KiB public output. Keep the 4 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. Stop within nine minutes total from tests through review, or sooner if done. Respect the shared 20 GiB GPU, 16 GiB host and 20 GB disk ceilings. Stop on a conflicting checkout or lock, failed check, excessive projection, allocation, timeout or other error. Give the failed stage, reason and available safe partial outputs. No automatic restart.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/071-characters/` on binary-causal-spectrum. Include commit, versions, seeds, test counts, time and peak resources. For each shared model give parameter bytes, CPU and GPU fit times and total prediction times separately. If available label the board-energy reading as whole-task including CPU checks and display use. Otherwise report unavailable. No energy efficiency claim. Keep the report below 64 KiB and total public output below 1 MiB. Exclude private paths, raw datasets, checkpoints, logs and credentials.
