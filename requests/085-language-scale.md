# 085 · How much do additional training text and longer exact contexts help?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/EXPAND.md). Review the code first. Use an isolated clean checkout of the exact code commit, the existing project environment and the shared GPU lock. Run ready requests 085–086 independently in numerical order, one at a time. Preserve existing work. No downloads, installations, unrelated reads or resubmission of earlier scored runs.

Use only project files pinned by the 077 and 083 splits and `binary/expand_sources.json`. Authenticate names, source digests and the disjoint splits as implemented. Treat all training files solely as bytes. Do not execute source material or emit corpus text. The three cumulative training sets have 3,567,005 original, 4,273,992 expanded Markdown and 11,117,213 mixed Markdown/Python targets. The mixed arm changes the type of content as well as the quantity. Keep its verdict separate.

Fit one sparse twelve-level model per corpus with identical six-level prefixes on CPU and CUDA. Retain 083's read4 address and original boost at all sizes. For the old reader samples reuse only 17900000 stream 79001 and 18300000 stream 83001. Enforce the fixed 077 six-byte model and 083 reader, prediction and loss checks. Expect 546,353,152 active vote entries including both readers. Every 512-column lookup contains two 256-byte distributions.

Open held-out documents only after fitting. Score all six conditions with and without retrieval. Positive paired gains mean lower loss in bits per byte. Pair the 206,579 targets in reports 061–084 by report, and the 149,109 JEPA transfer targets by the 11 groups defined in 083. Also use the fixed subset whose 32-byte span ending at the target does not occur in any training file. The development profiles use only earlier training-pool files.

For a pass with retrieval require supported new-report gains for expanded Markdown over original at depth six, twelve over six on expanded Markdown, and expanded twelve over original six both overall and on the unseen subset. Require the last comparison's overall transfer gain minus two standard errors above −0.02 bits per byte. Separately test whether mixed improves over expanded Markdown at twelve. Report all outcomes, individual corpus sizes, both stored layouts including maps, reader sizes, routing time, per-device joint timings, pooled accuracy, bits per byte, unseen coverage and paired effects.

After scoring, run the CPU generation diagnostic in the same command. Use stream 85004 with each prompt index for paired draws. Compare 1,024 self-fed bytes per prompt across three prompts, three training sets and two depths. Report per-condition generation throughput, valid UTF-8, repeated windows, copied training blocks, distinct bytes, long runs and printable rates. Retain hashes and counts only. These checks do not measure semantic quality.

## Checks, score and review

From the pinned project root, run the following block once. Require 155 passing tests without skips (27 shared, 27 lag, 25 scale, 28 next, 20 frontier, 28 expand), the RTX 4090 and the exact suite and smoke checks below. The full stage checks the smoke record and a maximum projection of 600 seconds before using the reserved scoring seed. Smoke seed 18499800. Skip the development pilot, seed 15200085. Reserve seed 18500000 exclusively for scoring.

~~~sh
timeout --kill-after=3s 836s bash -eu <<'STUDY'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=dc056b93f3f879fd122eed01771405b27d1f69bc
OUT=runs/085-language-scale
test "$(git rev-parse HEAD)" = "$CODE"
git diff --quiet HEAD --
test ! -e "$OUT"
mkdir -p runs/expand-tmp-085
export TMPDIR="$PWD/runs/expand-tmp-085"
PYTHONPATH=binary .venv/bin/python - <<'TESTS'
import unittest
import expand_run
if expand_run.suite_hash() != '422360bfe04c15f9b5e64ff63e8e75349981ddfa2e560f76b4e039e7fc534a46':
    raise SystemExit('Unexpected suite')
for name, count in [('shared',27),('lag',27),('scale',25),('next',28),('frontier',20),('expand',28)]:
    suite = unittest.TestLoader().discover('binary', pattern='test_'+name+'*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.testsRun != count or result.skipped or not result.wasSuccessful():
        raise SystemExit('Test failure, skip or wrong count')
TESTS
.venv/bin/python binary/expand_run.py --study 085 --device cuda --stage smoke --commit "$CODE" --out "$OUT"
.venv/bin/python - "$OUT" <<'CHECK'
import json, pathlib, sys
smoke = json.loads((pathlib.Path(sys.argv[1])/'smoke.json').read_bytes())
if (smoke['fixture'] != '984d1593bf8d8e9a4d766699e9ec27a3227c35dcf7bb313ce74b8cbbd457f228' or
        sum(x['vote_entries'] for x in smoke['models'].values()) != 99371008 or
        smoke['estimated_full_seconds'] > 600):
    raise SystemExit('Smoke mismatch or excess projection')
CHECK
.venv/bin/python binary/expand_run.py --study 085 --device cuda --stage full --commit "$CODE" --out "$OUT"
.venv/bin/python binary/expand_run.py --study 085 --device cuda --stage review --commit "$CODE" --out "$OUT"
STUDY
~~~

Require exact CPU and CUDA matches for all model digests and active votes. Smoke has 99,371,008 active entries. Review verifies record linkage and recomputes comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one paired standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. Show adverse results even if primary tests pass. A negative scientific result completes the run.

## Resources and return

Estimate two to seven minutes, under 8 GiB of GPU and 10 GiB of host memory, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and 690-second stage watchdog. Stop within fourteen minutes from tests through review. The two requests together have a 28-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on a failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/085-language-scale/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search if used, per-device fit and prediction times, model sizes and task-specific overhead separately. Label any board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw datasets, checkpoints, logs, credentials and private paths.
