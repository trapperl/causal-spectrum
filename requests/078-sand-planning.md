# 078 · Can learned forecasts choose a better command sequence for this board?

Claude Code, please run this study once on the owner's RTX 4090 under the [compute protocol](../COMPUTE.md#asking-for-a-run) and [fixed study design](../binary/SCALE-UP.md). Use an isolated clean checkout at the exact commit below, the existing environment and shared GPU lock. Run ready requests 076–078 in order, independently and one at a time. No package installations, unapproved downloads, unrelated reads or earlier scored jobs.

Train on 256 boards at 64 × 64 with both one-step outcomes, using streams 75001 and 75005 for boards and matched selector examples. Test on 64 new boards from stream 78001. Roll out all 16 sequences of four binary commands held six steps each, for 100,663,296 predicted cells. Score candidate terminal frames by counting grains in two mirrored target regions. Freeze forecasts and choices for both goals before simulating any test outcome. No repairs, true intermediate frames or extra motion rules in forecasting.

Require at least 60% of the available improvement from uniform choice to the oracle. Also require supported gains over the uniform mean, always pushing toward the target, and the inverted command mapping. Pair by board, averaging both goals. Finally, require a positive gain over the expectation from swapping chosen plans across boards, with one-sided permutation p ≤ 0.01. Stream 78002 draws 9,999 permutations preserving the two goal choices together. Include ties and the plus-one correction. Any missed condition fails the combined claim.

Show actual terminal grains for nested 2, 4, 8 and 16 plan menus. Report oracle hits, regret, prediction error, the exact shuffled expectation and permutation test, and the best fixed sequence per goal chosen in hindsight. Explicitly state whether that fixed strategy matches or beats the learned policy. Give all comparisons even when the combined test passes. Keep board zero in the summary. No extra data or rendering is needed.

## Checks before scoring

From the pinned project root, use the same shell throughout. Preserve existing work.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=12bb1ea87358a23682df3862cdaee7baac484ae1
OUT=runs/078-sand-planning
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/scale-tmp-078 || exit 1
export TMPDIR="$PWD/runs/scale-tmp-078"
for suite in shared lag scale
do
  .venv/bin/python -m unittest discover -s binary -p "test_${suite}*.py" -v || exit 1
done
.venv/bin/python binary/scale_run.py --study 078 --device cuda --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 79 tests passing (27 shared, 27 lag, 25 scale) with no skips, RTX 4090, suite digest `defea4e8a66061e2a687c8017884e5f8da9e89fdf498a88cfdba0a365becc8e5`, smoke fixture `9b1ba3388fd0313930d018dc5a3f8c871adfe9f77151b798297983b2b9b8eff9`, and 18,874,368 active smoke vote entries across the fitted models. The projected full duration must be at most 360 seconds. Smoke seed 17799800. Pilot seed 15170078 is for development only. Skip the pilot. Reserve seed 17800000 exclusively for the scored stage.

## Score and review

~~~sh
.venv/bin/python binary/scale_run.py --study 078 --device cuda --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/scale_run.py --study 078 --device cuda --stage review --commit "$CODE" --out "$OUT" || exit 1
~~~

Require exact CPU and CUDA matches for all model digests and active votes. The review checks record linkage and reconstructs comparisons and decisions with absolute tolerance 1e-12 for derived statistics. Report gains and one standard error. Use unrounded decisions and no multiplicity adjustment. A gain above two paired standard errors is supported, below minus two is adverse and otherwise inconclusive. The lower gain bound subtracts two standard errors. Report adverse results. A negative scientific result completes the run.

## Resources and return

Estimate 1–5 minutes, below 5 GiB GPU and 7 GiB host, under 100 MB local output and under 1 MiB public output. Keep the 8 GiB CUDA allocator cap, 12 GiB host guard and eight-minute stage watchdog. Stop within nine minutes total from tests through review, or sooner if done. The three jobs together have a 27-minute run budget. Respect shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop on any failed check, conflicting checkout or GPU lock, excessive projection, allocation failure, timeout or other error. Report stage, reason and safe available partial records. No tuning or automatic retries.

Return screened `smoke.json`, `summary.json`, `review.json` and a concise `report.md` under `results/078-sand-planning/` on binary-causal-spectrum. Include code commit, versions, seeds, tests, time and peak resources. Report position search separately if used, per-device fit and prediction times and stored bytes per model. If available label board energy as whole-task including CPU checks and display activity. Otherwise say unavailable. Keep the report under 64 KiB and total public output under 1 MiB. Exclude raw data, checkpoints, logs, credentials and private paths.
