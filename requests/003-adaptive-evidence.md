# 003 · Adaptive evidence and memory

Please review and run [experiment 003](../binary/NIGHT.md) once on the RTX 4090 following [COMPUTE.md](../COMPUTE.md#overnight-runs). Use branch `binary-causal-spectrum`, exact **code commit `73a5ac296f0494a524fcff5231c19eb020348595`**. The request is in the next commit. Preserve local work and use the existing virtual environment. No downloads, new packages, extra services or changes outside this project. Run one GPU job at a time.

## Question

Can the binary model learn when to trust or reverse memory, when another observation is worth its cost and when to search for a different rule? Compare adaptive stopping with the development-selected fixed budget on the same clean audit episodes. We expect a positive paired cost gain on standard worlds. A negative gain counts against it. Treat gains within two block standard errors of zero as inconclusive. Report coverage, answered accuracy, observations, search frequency and deferrals alongside cost. The strongest test is whether search concentrates on new combinations and exceptions while valid memories need less evidence. Expect a common sensor fault to fool the policy. Keep stress scores separate.

## Review and smoke

Inspect the code first. Run from the repository root at the pinned code revision. Use a fresh output directory. Stop on a wrong revision, previous output, active GPU experiment, failed tests or skipped CUDA parity check. The following commands assume Bash and the existing project environment.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=73a5ac296f0494a524fcff5231c19eb020348595
OUT=runs/003-adaptive-evidence
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/003-tmp
export TMPDIR="$PWD/runs/003-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_night*.py' -v || exit 1
.venv/bin/python binary/night_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT"
~~~

Check the exit status and `smoke.json`. Require `ready`, the requested commit, CUDA, 3,840 CPU/GPU prefix comparisons and the committed CPU digest. Winner IDs, fit errors, ties, decisions and counts must match exactly. Smoke uses base 299800 for parity and base 299900 for one independent, production-size timing block. Record measured throughput and estimated full seconds. **Do not start full if the estimate exceeds the remaining eight-hour budget**, the script refuses, or any resource check fails. Report the reason.

## Full run

Continue in the same shell at the same code revision. Do not adjust settings in response to early scores.

~~~sh
.venv/bin/python binary/night_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT"
~~~

There are 320 separate fits with 61,440 episodes per seed and 12 seeds per block, totaling 235,929,600 episodes. For block j from 0 to 319 the seed base is 400000 + 100j. Offsets 0–3 train the policy and 10–11 select its support and fixed baseline. **Reserve 20–23 for standard evaluation and 30–31 for stress evaluation** in each block. These evaluation seeds never enter optimization. The runner handles all splits.

## Limits, checkpoints and stopping

Estimated runtime is roughly 2–6 hours, subject to the measured smoke estimate. A short run should finish immediately. No padding. Use a **hard eight-hour deadline from the start of smoke**, including time between stages and interruptions. The program enforces that deadline, stops starting work near it and arms a separate 25-minute progress watchdog. It writes one atomic checkpoint and refreshes the partial summary per completed block. Stop on any error, memory pressure, unexpected device, comparison mismatch, missed checkpoint or resource limit. Do not launch another job on failure.

Estimated usage is under 4 GiB GPU memory and 4 GiB host memory. The PyTorch allocator cap is 2 GiB. Keep total job usage below 20 GiB GPU memory, 16 GiB host memory and 20 GB local output. Expected checkpoint volume is well under 1 GiB. Leave large artifacts local.

For an owner-directed continuation after an interruption only, preserve the same folder, environment and code commit. Re-establish the shell variables above without running smoke again. The following command verifies checkpoints and retains the original deadline. Do not retry failures automatically.

~~~sh
.venv/bin/python binary/night_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" --resume
~~~

## Return through the mailbox

After the job finishes or stops, return to the mailbox branch, preserving other commits. Only then publish screened `smoke.json`, `summary.json` and a concise `report.md` under `results/003-adaptive-evidence/`. Keep the **combined public output below 1 MiB**. Leave logs, checkpoints, host identifiers and paths private. If a stage failed, return the report with the stage, sanitized error, completed count and any usable partial summaries. Do not create the results directory on the branch while work is in progress.

Report the code hash, parity outcome, measured and estimated time, actual time, completed blocks and peak memory. For standard and stress suites separately, compare adaptive, fixed, memory-only and full search. Include paired gains with standard errors, coverage and answered accuracy, probes and search frequency by family, effects of common faults, and any important weakness. Report simulated effort separately from actual machine runtime.
