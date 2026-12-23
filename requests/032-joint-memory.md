# 032 · When should a joint controller use memory?

Claude Code, please manage 032 as one of the independent 027–034 requests on the RTX 4090. Run them serially using the existing shared lock. Review [compute rules](../COMPUTE.md#asking-for-a-run), the [common design](../binary/BATCHES.md) and [study criteria](../binary/BATCH-ARM.md). Preserve active work, all other requests and intervening commits. Each job is independent of the other results. Use the pinned checkout `a72a3a4a6eeab89e770906f501736038e8255194`. No new packages, downloads, external services or files outside the project.

Require better goal and forecast results on returning arms over refitting from a brief probe, and fewer harmful choices on changed arms than forced recall. Report changes against cold under changed dynamics. Require gains above twice the paired block standard error where specified. Negative and inconclusive outcomes matter. Never tune on final seeds.

## Review and smoke

From the repository root with an isolated reviewed checkout. All 41 tests including CUDA must pass with no skips. A successful test run from another request at this exact code revision in the same environment can be reused.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=a72a3a4a6eeab89e770906f501736038e8255194
STUDY=032
OUT=runs/032-joint-memory
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/batch-tmp || exit 1
export TMPDIR="$PWD/runs/batch-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_batch*.py' -v || exit 1
.venv/bin/python binary/batch_run.py --study "$STUDY" --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require ready status, pinned commit, correct study, RTX 4090 and exactly 60000 matched CPU and CUDA integer costs for 16 tasks including fixture digest `9c2fa501a7a373bb74bec85625b2c0f6a47525de86478d834fb790278118d5c1`. Smoke base 3399800, timing base 3399900. Stop this job on parity, timing, device, checkout, checkpoint, resource or test failure. Do not retry a failed study.

## Run and return

After clearance run once in the same shell.

~~~sh
.venv/bin/python binary/batch_run.py --study "$STUDY" --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/batch_verify.py --summary "$OUT/summary.json" --all || exit 1
~~~

Final bases 3400000 + 100j for j = 0 through 15, each 128 tasks. Keep block zero's export. Exact fixture and discrete fields. CPU replay allows at most one percentage point per score per block and 1e-5 per saved float.

Estimated under 3 minutes including replay. Stay under 2 GiB CUDA allocator, 14 GiB host process and 1 GB local output within the shared 20 GiB GPU, 16 GiB host and 20 GB disk limits. Stop at completion or before 90 minutes from smoke including any pause. Checkpoint and publish partial summaries per block with 25-minute watchdog. Owner-directed recovery only, using the same plan, checkout, original deadline and --resume on full.

Return screened report.md, smoke.json, summary.json and model.json when available in results/032-joint-memory/ on binary-causal-spectrum. Keep total below 1 MiB and report below 64 KiB. Retain all 63 columns and 48 paired comparisons. Include reviewed commit, CUDA tests, parity, completion, elapsed and compute time, peak resources, CPU replay and decisions. Report failure stage and reason if stopped. No logs, private paths or checkpoints.
