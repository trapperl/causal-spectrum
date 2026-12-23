# 006 · Can the learner recognize the limits of its knowledge?

Queue on `binary-causal-spectrum` for local review. This study needs no outputs from 003, 004 or 005. Use the available local scheduling slot and the [compute rules](../COMPUTE.md#overnight-runs). Preserve other jobs, local work and the GPU lock. If the slot is busy, keep this pending without creating a results folder. Use only the existing project environment. No installs, downloads, network calls by the study or changes outside the project.

Review the [design and CPU pilots](../binary/BOUNDARIES.md). Use the exact code commit `8b7296cd3a9f131b042f6a10c9412151d2be0758`. Run from the pinned checkout, not the request commit.

## What would count as a useful boundary?

The policy can submit an original three-instruction recipe, select a four-instruction extension, ask a question or defer. Score the entire 64-row behavior. A wrong formula costs 100, abstention 30 and each new question 1. Every task has 16 worked examples, at most eight extra questions and 16 inaccessible rows. Scores reflect one chosen tradeoff.

- Primary result is `paired["all/vs_fixed"]["loss"]`. Positive gain favors learned stopping over a fixed question count selected on development tasks. Negative gain counts against the hypothesis. Treat a gain within two paired block standard errors of zero as inconclusive. Compare mean cost with always declining, random questions, stopping at the first unique fit and the two forced-answer controls. Flag if always declining is cheaper.
- Report coverage, exact correct and wrong counts, accuracy among answered tasks, mean questions and mean cost. Check whether the learner rejects clean known goals too often. Report its use of extended recipes, repairs and spoiled answers. Report incorrect answers to hidden exceptions separately from answers to the averaging operation held out from training.
- Report deferrals and wrong answers on the twins alongside the clean controls. Identical observable histories must give identical actions. Count each pair as dependent. Use the summary's block standard errors. Keep negative results.

## Local checks and smoke

Run the stages in order from the project root in one shell. Stop on a failed command.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=8b7296cd3a9f131b042f6a10c9412151d2be0758
OUT=runs/006-knowledge-limits
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/006-tmp || exit 1
export TMPDIR="$PWD/runs/006-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_bound*.py' -v || exit 1
.venv/bin/python binary/bound_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require all 27 tests including CUDA. Require successful smoke exit, `ready`, CUDA device, correct revision, exact digest `e30ccc969d699920e9056f3e66083d99c80eb639221c810dbabaa651e7cd96e9` and `cuda_cpu_comparisons` equal to 13,172. This covers 148 trajectories with 89 exact outputs each, including questions, margins, candidate IDs, mismatches, ties and whether any possible question separates the leaders. The matrix products count binary entries exactly. No tolerance is allowed.

Smoke uses four examples per condition at base 799800. Time one separate full-size block at base 799900. Record timing, estimated total, throughput and resource peaks. The runner reports 256 examples per condition divided by block seconds as books per second. Stop if the measured projection does not fit the original budget.

## Full run

~~~sh
.venv/bin/python binary/bound_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Use 128 independent blocks at 256 examples per condition. For block j from 0 to 127 the base is 800000 + 100j. Train at the base, select the fixed question budget at base + 10 and reserve base + 20 for evaluation. Training and selection use seven conditions each, testing uses eight. That gives 229,376 training tasks, 229,376 development tasks and 262,144 test tasks. Each block trains from scratch. No tuning on test results. CPU bases 798100, 798200, 799400, 799500 and 799600, smoke and GPU timing are excluded.

## Limits and screened return

Rough estimate before measurement is 2–30 minutes, under 2 GiB of CUDA allocator use, under 4 GiB host RAM and under 1.1 GB local output. Finish as soon as complete. Hard stop eight hours from smoke start including interruptions. Atomic checkpoints and a usable partial summary follow each block. A 25-minute watchdog stops stalled work. Stop on pressure, errors, failed parity, insufficient time or unsafe resource use. Retain the 2 GiB CUDA allocator cap and 14 GiB process guard. Stay within 20 GiB GPU, 16 GiB system memory and 20 GB local output. Do not retry automatically.

For owner-directed recovery only, restore the original environment, commit, variables and output directory, then run the full command with `--resume`. Never repeat smoke to extend the deadline.

After completion or failure, return to the mailbox branch. Publish only screened `smoke.json`, `summary.json` when available and a short `report.md` under `results/006-knowledge-limits/`. Keep their combined size below 1 MiB. Include run status, SHA, completed blocks, times, peak memory and the comparisons above. For failure, include phase, sanitized cause and any partial results. Keep all logs and checkpoints local.
