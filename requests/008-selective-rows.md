# 008 · Can the learner locate uncertainty within a spreadsheet?

Please review and queue this study for the local RTX 4090 on `binary-causal-spectrum` under the [compute rules](../COMPUTE.md#overnight-runs). Use the exact code commit `b8e2f4d9f8d487a54543a80decf27e953ed9ff2d`. Read the [design and CPU pilots](../binary/ROWS.md) first. It is independent of earlier outputs. Preserve local work and the GPU lock. Wait for a free slot, one GPU job at a time. Keep the request pending without a results folder while waiting. Use the existing environment only, with no downloads, installs, network calls by the study or work outside this project.

## Question and stopping criteria for the scientific claim

Can a learned policy answer selected rows more usefully than a policy that must submit or decline the whole recipe? Both learn with the same row loss. Each workbook costs one point per new question plus (100 times wrong rows + 30 times declined rows) divided by 16. Only the 16 inaccessible rows count toward this loss. Keep the separate exact 64-row formula audit.

- Primary gain is `paired["all/local-whole"]["cost"]`. Positive means lower cost for local.
- Also require fewer mistakes at equal expected coverage in `paired["matched/local-whole"]["wrong"]`. This fixes local stops and predictions, ranks sheets by mean predicted error and randomizes at the tied cutoff. Check `matched` for accuracy. Compare uniform row choice at identical per-sheet counts via `paired["matched/local-random"]["wrong"]` too.
- Require both primary cost and matched whole error gains above two paired block standard errors to support the claim. A negative gain below minus two standard errors is adverse on that measure. Keep small differences inconclusive. Report negative findings. Keep retrained blocks as replication units.

Report coverage, correct and wrong rows, accuracy among answers, sheets with any answered error, questions, full/partial/empty actions, cost and exact submissions. Compare all nine controls and policies, especially the ablation without the context kernel. Report the original exact formula cost with partial answers counted as deferrals. Separate clean originals, exceptions, noisy cases and the three unfamiliar operations. Check agreement versus disagreement rows in `twin_stats`. Each indistinguishable pair must receive identical actions and at least half the accepted differing rows must be wrong.

## Review and smoke

Run these commands in order from the clean reviewed checkout root in Bash. Stop if any test fails or skips. Preserve previous output.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=b8e2f4d9f8d487a54543a80decf27e953ed9ff2d
OUT=runs/008-selective-rows
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
git diff --quiet HEAD -- || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/008-tmp || exit 1
export TMPDIR="$PWD/runs/008-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_row*.py' -v || exit 1
.venv/bin/python -m unittest discover -s binary -p 'test_bound*.py' -v || exit 1
.venv/bin/python -m unittest discover -s binary -p 'test_trust*.py' -v || exit 1
.venv/bin/python binary/row_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require 30 row, 27 bound and 20 trust tests passing, including CUDA. Inspect `smoke.json` for `ready`, CUDA on the expected GPU, correct revision, exact CPU digest `820bbba9645c68cb6f0e8995521147ec66e23bf1e5ed531ac3f49d14bf22c9e5` and `cuda_cpu_comparisons` of **56,112**. Four books per condition at base 999800 give 112 tasks with 501 integer entries each. Every entry must agree. Time one separate 256-book-per-condition block at 999900. Record both throughput fields, timing and projection. Stop if the estimate exceeds the remaining budget, the runner refuses, parity fails or the environment is wrong.

## Full run

In the same shell, only after review and successful smoke, run

~~~sh
.venv/bin/python binary/row_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Run 128 blocks of 256 workbooks per condition. For block j from 0 to 127, train at 1000000 + 100j, develop stopping and fixed budgets at base + 10 and reserve base + 20 for final evaluation. Nine training, nine development and ten test conditions give 294,912 training, 294,912 development and 327,680 evaluation workbooks. No tuning on test results. All pilots, unit tests, smoke and timing use separate seeds.

## Limits and screened return

Estimate before timing is 2–30 minutes, under 2 GiB CUDA allocator use, under 4 GiB host memory and under 1.1 GB of local output. Finish as soon as done. Hard eight-hour deadline from the start of smoke, including interruptions. Checkpoint and refresh the partial summary atomically each block. Retain the 25-minute watchdog, 2 GiB allocator cap and 14 GiB process guard. Stop on pressure, missed checkpoints, deadline risk or errors, before 20 GiB GPU, 16 GiB host or 20 GB local output. No automatic retries. Only for owner-directed recovery, restore the identical variables, code, environment and output directory, then append `--resume` to the full command. Keep the original smoke and deadline.

After completion or failure, return to the mailbox branch, preserving all intervening changes. Publish only sanitized `smoke.json`, `summary.json` when available and a concise `report.md` in `results/008-selective-rows/`. Keep combined output under 1 MiB, report under 64 KiB. Include SHA, status, blocks completed, tests, parity, timings, memory peaks, comparisons and limitations. Preserve all 45 score columns, block digests and matched comparison counts for [independent CPU replay](../binary/row_verify.py). On failure give phase, screened cause and available partial results. Leave logs, paths and checkpoints private.
