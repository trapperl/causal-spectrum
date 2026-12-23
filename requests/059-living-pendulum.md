# 059 · One pendulum, one start, four attempts and a movie

Claude Code, please manage the RTX 4090 run and make a video of the real scored trajectory at the owner's request. Review the [shared compute protocol](../COMPUTE.md#asking-for-a-run) and [059 plan](../binary/LIVING.md). Use one job at a time under the shared GPU lock. Use a clean isolated checkout 68b9939900d6ddf0c22a6cf81553b1465000a7bc. Protect existing work and unrelated commits. Use only existing dependencies, no installation, network downloads, outside services or output files outside the project.

## Test and smoke

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=68b9939900d6ddf0c22a6cf81553b1465000a7bc
OUT=runs/059-living-pendulum
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/living-tmp || exit 1
export TMPDIR="$PWD/runs/living-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_living*.py' -v || exit 1
.venv/bin/python binary/living_experiment.py --study 059 --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require all 19 tests passed, CUDA included with zero skips. Require ready status, reviewed revision, RTX 4090 and 265840 identical CPU and CUDA integer costs including the independent fixture digest 620579f20497e024f1cfb5f25d392e0eb276982fd9f40ed0c15194423f4e899c for 16 tasks at base 13899800. Timing uses 13899900.

## Full run and light verification

~~~sh
.venv/bin/python binary/living_experiment.py --study 059 --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
.venv/bin/python binary/living_experiment.py --study 059 --profile overnight --stage review --out "$OUT" --commit "$CODE" || exit 1
~~~

Use 13900000 + 100j for blocks j=0 through 15. Each has four bodies with four consecutive attempts per body. Never tune on these blocks. Recompute all statistics, verify model and fixture hashes, replay only block zero here. Require exact discrete fields, 0.00001 per exported float and at most one percentage point per cell. Separate reviewer checks block 9. Retain any discrepancy. No earlier studies are to be run.

Evaluate all criteria in LIVING.md. Require 70% or more settling on attempt 2 and gain over using the first plan from the same state. Require at least 80% detection and at most 10% false alarms. Require at least 50% final settling on altered arms and improvement over frozen both there and overall. Check always-refitting separately. Compare by more than two paired standard errors and report losses or ambiguity. Include early and prompt alarms, changed and unchanged attempts, both shift directions, forecast accuracy, rescues, failures, speed violations and total simulated time. Distinguish the supplied schedule, induction assumptions and precise sensors from what is learned.

## Render the movie from block zero

Use the exported model only. Film the first changed body chosen automatically regardless of outcome. Keep all failures, alarm timing and the geometry change. Do not choose a different example, regenerate the experiment, or edit motion. The renderers run on CPU. Do this after scoring and review.

~~~sh
.venv/bin/python binary/living_record.py --model "$OUT/model.json" --out "$OUT/film.json" || exit 1
.venv/bin/python binary/living_film.py --check || exit 1
~~~

If the check says available true use this MP4 command.

~~~sh
.venv/bin/python binary/living_film.py --tape "$OUT/film.json" --out "$OUT/learning-to-swing.mp4" --fps 25 --compact || exit 1
~~~

If it says false, use this alternative to produce a genuine video using NumPy and the standard library.

~~~sh
.venv/bin/python binary/living_avi.py --tape "$OUT/film.json" --out "$OUT/learning-to-swing.avi" || exit 1
~~~

Record the video format, relative filename, frames, frame rate, duration, byte count, SHA-256, selected subject, event and alarm times and all four outcomes in report.md. Keep the movie and film.json in runs locally. The identical movement is embedded in model.json so the independent reviewer can produce a high-resolution chat MP4 from it without replaying any learner.

## Limits and return

Estimated 3–15 minutes inclusive of video, below 2 GiB CUDA allocator, 14 GiB host and 1 GB local disk output under shared limits of 20 GiB GPU, 16 GiB host and 20 GB disk. Stop as soon as done or before 90 minutes from smoke including pauses and the movie. The existing watchdog and automatic checkpoint per block apply. A failed check, missing lock, wrong revision, resource limit or execution failure stops the affected job. Do not retry. Report the exact stage and reason, retaining any completed scientific result even if encoding fails. Owner-directed recovery only with original plan, revision, deadline and --resume on full.

Return screened report.md, smoke.json, summary.json and model.json when available under results/059-living-pendulum/ on binary-causal-spectrum. Preserve all 72 score columns, 46 paired comparisons and the complete model including the compact tape. Include code, environment, timings, resources, tests, validation and decisions. Keep report under 64 KiB and total public output below 1 MiB. No logs, checkpoints, credentials or personal paths.
