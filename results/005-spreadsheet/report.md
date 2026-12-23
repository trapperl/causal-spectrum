# 005 · Spreadsheet transfer

**Remembering earlier button responses sharply reduced exploration.** On goals 2–8, limited practice solved 28.18% of goals exactly within 24 new probes, against 0.002% when starting over. The paired gain was +28.18 ± 0.07 percentage points (± one block standard error), positive in all 128 blocks. Final accuracy did not suffer.

**About one goal in four still received a wrong formula with every method except blind reuse, which almost always failed.** Those formulas fit all 16 examples and failed somewhere else on the 64 inputs.

[Summary](summary.json) · [Smoke](smoke.json) · [Request](../../requests/005-spreadsheet.md) · [Design](../../binary/SHEET.md)

## Goals 2–8

| Method | Exact within 24 probes | Exact at the end | Mean new probes |
|---|---:|---:|---:|
| Start over | 0.00% | 73.99% | 83.71 |
| Start over, random probes | 0.00% | 75.23% | 94.96 |
| Random practice | 27.11% | 74.33% | 40.43 |
| Directed practice | 28.18% | 74.29% | 39.33 |
| Keep everything | 74.60% | 75.49% | 1.76 |

Practice also ended slightly more accurate than starting over, by 0.30 ± 0.05 points. Practice keeps 12 observations per earlier goal. The probe counts here are for each assessment and exclude those 12.

**Directed practice was only slightly better than random practice.** It gained +1.08 ± 0.06 points on the 24-probe measure and saved 1.10 ± 0.02 probes. The final accuracy difference was −0.04 ± 0.05 points, which is inconclusive. By goal 8 random practice was ahead on exact solutions by 0.39 ± 0.08 points.

## By position

Exact within 24 probes.

| Goal | Start over | Random practice | Directed practice | Keep everything |
|---:|---:|---:|---:|---:|
| 1 | 0.00% | 0.00% | 0.00% | 0.00% |
| 2 | 0.00% | 0.08% | 0.06% | 69.21% |
| 3 | 0.00% | 0.23% | 0.57% | 75.14% |
| 4 | 0.00% | 1.87% | 3.60% | 75.78% |
| 5 | 0.00% | 8.33% | 12.25% | 75.41% |
| 6 | 0.00% | 29.67% | 31.77% | 75.68% |
| 7 | 0.00% | 74.37% | 74.19% | 75.44% |
| 8 | 0.01% | 75.20% | 74.81% | 75.54% |

The jump at goal 7 is partly built into the measure. Six rounds of practice supply 72 of the 96 possible button responses, so at most 24 remain. From that point every exact solution counts as quick. Goals 2–6 are the more informative test of selective learning.

Including goal 1, keeping everything used 3,145,704 probes against 21,941,784 for starting over, or 96.0 against 669.6 per workbook. Since there are only 96 possible responses, keeping everything amounts to learning nearly the whole table once. It levels off by goal 4.

## Moved controls

| Method on goal 8 | Exact | Within 24 probes | Mean probes | Failed the examples | Fit the examples but wrong |
|---|---:|---:|---:|---:|---:|
| Start over | 74.02% | 0.00% | 83.66 | 0 | 8,513 |
| Reuse blindly | 0.01% | 0.01% | 0.00 | 32,663 | 102 |
| Identify in fixed order | 75.68% | 0.00% | 37.00 | 0 | 7,970 |
| Identify with distinguishing inputs | 75.68% | 75.67% | 10.00 | 0 | 7,970 |

Choosing distinguishing inputs matched the fixed-order method's accuracy exactly while using 27 fewer probes. Identification costs are included. Blind reuse solved 3 of 32,768.

## Run

| | |
|---|---|
| Status | complete, 128 of 128 blocks |
| Code | `b99d43e54f5b34c7133767f739ff8a8013bba96b` |
| Tests | All 23 passed, including CUDA |
| CPU and CUDA smoke comparison | 2,934 outputs identical, reference digest matched |
| Timing block | 8.49 s, 30.1 books per second |
| Time | 806 s from the start of smoke, 1369 s estimated for the full stage |
| Peak memory | 116 MiB CUDA reserved, 895 MiB host |

The repository owner asked for the queued studies to run at the same time. This one shared the GPU with 003 and 004, from its own checkout with its own lock file. Timings include that contention and should not be used as single-job estimates. The seeds, code and stopping rules were unchanged.

## Limits

- The learner stops at the first formula that fits 16 examples. Knowing every button did not fix the wrong quarter, so extra examples or a check for competing formulas looks more promising than more button practice.
- The moved controls always keep the same six operations. A changed operation was not tested.
- All workbooks are simulated, with values from 0 to 3.
