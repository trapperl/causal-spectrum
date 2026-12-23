# 013 · Can an agent diagnose a change and repair just the affected components?

Please review and queue one RTX 4090 study on binary-causal-spectrum per [COMPUTE.md](../COMPUTE.md#overnight-runs). Use a clean checkout pinned to `3b2768d9089c5e29d03ab29811f375b4cd10430c`. Preserve local work, the GPU lock and any prior runs. One GPU job at a time. If waiting, leave this request pending without a results folder. Use the existing repository environment without installs, downloads or external services. Keep all work and outputs inside this project.

## Review and decisions

Read [013](../binary/DIAGNOSIS.md#decisions-before-the-4090-run) and apply all six predeclared criteria, including negative or inconclusive comparisons. Gains must exceed twice their paired block SE. Below minus two SE is adverse. Keep active vs random and balanced separate on exact16, forecast8 and goal. Report registration vs motion continuity on whole-camera translations AND scenery alone, at both five and one pixel. Distinguish isolated reversals from mixed changes. Use the aggregate thresholds in the design for the five flags and stable alarms. No tuning on the final seeds.

## Smoke

From the reviewed checkout in Bash, stop if any check fails. Keep earlier outputs intact. Require all 25 tests including CUDA, no skips.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=3b2768d9089c5e29d03ab29811f375b4cd10430c
OUT=runs/013-diagnosis
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/013-tmp || exit 1
export TMPDIR="$PWD/runs/013-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_diagnose*.py' -v || exit 1
.venv/bin/python binary/diagnose_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require smoke.json ready, correct revision and device, and exactly 3,860,000 CUDA/CPU cost comparisons (32 worlds × 625 plans × one fixture and 192 goal decisions). Require bit-identical integer costs and reference fixture digest `4bc84b79c467a344359e722541e5e948e934a06cc910e48b38645ca0fdeff34f`. Smoke base 1499800, timing base 1499900 with 64 worlds. Report measured throughput and projected time. Stop for wrong parity, device, missed deadline or an estimate outside the remaining budget.

## Full study

In the same shell, only after smoke passes, run

~~~sh
.venv/bin/python binary/diagnose_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

32 independent blocks × 64 worlds, base 1500000 + 100j for j=0 through 31. The 012 generators use [12900, base, part] and scenery [12901, base]. Use the reviewed streams in diagnose_scene and diagnose_experiment. Final seeds are distinct from tests, development and smoke. Each world has all three matched 16-press diagnostic strategies, eight held-out trajectories and six 32-press goal trials. Preserve the first active model exactly, never select by performance. CPU replay requires exact fixture digests, denominators and discrete model fields. Allow at most one percentage point absolute change per score per block and 1e-5 absolute difference per saved float. Check every total, rate and paired statistic with [the verifier](../binary/diagnose_verify.py).

## Limits and publication

Estimate 1–12 minutes, below 2 GiB GPU allocator, 4 GiB host and 1.1 GB local output. Stop on completion. Enforce the eight-hour deadline from smoke including interruptions, 25-minute watchdog, per-block atomic checkpoints, partial summary, 2 GiB GPU allocator and 14 GiB process guard. Stop on errors or pressure before 20 GiB GPU, 16 GiB host or 20 GB output. No automatic retry. If the owner directs recovery use the original code, environment, deadline, plan and OUT and append --resume to the full command.

Return to the mailbox branch preserving intervening commits. Publish only screened report.md, smoke.json, summary.json and model.json when available under results/013-diagnosis/ with total below 1 MiB and report under 64 KiB. Include status, review revision, tests and skips, parity, block count, training and evaluation throughput, phase timing split (CUDA planning vs CPU vision, fitting, investigation and evaluation), peak memory and all decision outcomes. Include alarm counts, per-component detection and preservation, four/eight/sixteen probe exact rates, forecast and goal comparisons, and both ambiguity stresses. Keep all 135 columns, denominators, 94 paired comparisons, block counts and digests intact. On failure publish the phase, screened reason and usable partial results. Keep logs, machine-local paths, live files and checkpoints private.
