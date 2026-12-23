# 005 · Can a binary learner teach itself a spreadsheet?

Queue on `binary-causal-spectrum` behind the earlier GPU jobs. Keep pending while 003 or 004 is active or waiting its turn. Do not change an active checkout, compete for the GPU or make a results folder while waiting. This study is independent of earlier scores. After earlier jobs finish and their reports are posted, review and run under [COMPUTE.md](../COMPUTE.md#overnight-runs). One GPU job at a time. Preserve local work. Use only the existing environment and project files. No installs, downloads or external services.

Use exact code commit `b99d43e54f5b34c7133767f739ff8a8013bba96b`. Read [the study design and CPU pilot](../binary/SHEET.md). Do not run from the later request commit.

## Decision to make

Can previously discovered button responses reduce the exploration required to construct new spreadsheet formulas? Each workbook has eight different goals. Give the learner 16 example rows per goal. Count a solution only if the proposed formula recalculates correctly on all 64 inputs. No audit outcomes enter the learner.

- Primary measure is `paired["later/practice-fresh"]["quick"]`. Compare the fraction of goals 2–8 solved exactly using at most 24 new probes. Practice retains only 12 observations per earlier goal. Each assessment continues independently to a fit on all examples and discards any extra learning. Also report mean probes and final exact rates for both arms. A negative gain counts against the hypothesis. Treat gains within two paired block standard errors of zero as inconclusive. Flag any tradeoff in final accuracy.
- Report positions 1–8 separately. Test whether directed practice beats equal-budget random practice. A tie suggests that remembering observations is sufficient here. Compare all-goal cumulative probes for carry versus fresh including goal one. Report early plateaus and reversals.
- Replay the last goal with controls moved. Compare recognition by distinguishing inputs with fixed-order identification, blind reuse and starting over. Include identification costs, exact solves, example failures and other incorrect formulas.

## Review, tests and smoke

Run from the project root at the pinned commit. Use the same shell for the full stage. Stop on any command failure.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
CODE=b99d43e54f5b34c7133767f739ff8a8013bba96b
OUT=runs/005-spreadsheet
test "$(git rev-parse HEAD)" = "$CODE" || exit 1
test ! -e "$OUT" || exit 1
mkdir -p runs/005-tmp || exit 1
export TMPDIR="$PWD/runs/005-tmp"
.venv/bin/python -m unittest discover -s binary -p 'test_sheet*.py' -v || exit 1
.venv/bin/python binary/sheet_run.py --profile overnight --stage smoke --commit "$CODE" --out "$OUT" || exit 1
~~~

Require all 23 tests including CUDA, successful smoke exit, `ready`, correct revision and device, exact CPU reference digest `0dae7c049877dd439ec06871b753f2cbca60729491d0760686d4ad5f79814906` and `cuda_cpu_comparisons` equal to 2,934. This checks 978 program searches for identical winner, cost and tie count. Smoke uses four books at 749800. Time a separate 256-book block at 749900. Record measured throughput, projected full seconds and peak memory. Stop if the estimate does not fit.

## Full run

~~~sh
.venv/bin/python binary/sheet_run.py --profile overnight --stage full --commit "$CODE" --out "$OUT" || exit 1
~~~

Use 128 blocks of 256 independent workbooks, 32,768 sequences and 262,144 goal instances before paired comparisons. Seed for block j is 750000 + 100j for j from 0 through 127. All final blocks are reserved tests. CPU pilot seeds 749500 and 749600, CPU timing 749400, smoke and GPU timing are excluded. No changes based on final scores. CUDA scores 17,496 programs per search using integer operations.

## Limits, stop and return

Budget estimate is roughly 5–45 minutes before measurement. Finish early when complete. The hard stop is eight hours from smoke start across interruptions. A 25-minute watchdog covers stalled blocks. Each completed block writes an atomic local checkpoint and updates a usable partial summary. Expect under 2 GiB CUDA allocator usage, under 4 GiB host RAM and under 1.1 GB scratch output. Stop on errors, failed parity, pressure, stalls, an unsafe environment or insufficient time. Observe the 2 GiB allocator and 14 GiB process limits and the overall 20 GiB GPU, 16 GiB host and 20 GB local ceilings. Never retry automatically.

For owner-directed recovery after interruption only, restore the same checkout, variables, output folder and environment and repeat the full command with `--resume`. Do not repeat smoke or reset the deadline.

Return to the mailbox branch after completion or failure. Publish only screened `smoke.json`, `summary.json` when available, and a short `report.md` under `results/005-spreadsheet/`. Keep the combined public output below 1 MiB. Include status, code SHA, completed blocks, timing, memory, comparisons above and limitations. On failure include phase, sanitized cause and available partial results. Keep checkpoints and logs local.
