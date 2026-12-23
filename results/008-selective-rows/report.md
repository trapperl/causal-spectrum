# 008 · Selective rows

**The claim is supported. The learner can locate much of its uncertainty within a sheet.** Both required measures passed, in all 128 blocks (± one paired block standard error).

- **Cost:** answering row by row beat the whole-sheet policy by +1.82 ± 0.01 points per sheet.
- **Mistakes at equal expected coverage:** 230,540 against 331,879 expected for whole sheets, a gain of +1.93 ± 0.01 mistakes per 100 hidden rows. Accuracy on answers was 94.20% against 91.65%. Choosing the same number of rows at random on each sheet gave 89.92%, and local's gain there was +3.24 ± 0.01.

**Most of the cost gain came from the twins.** They are 20% of the sheets and supplied 1.33 of the 1.82 points. The unfamiliar operations supplied 0.55. On clean known recipes and single-row exceptions, the whole-sheet policy was cheaper.

[Summary](summary.json) · [Smoke](smoke.json) · [Request](../../requests/008-selective-rows.md) · [Design](../../binary/ROWS.md)

## All sheets

327,680 test sheets with 16 hidden rows each. A question costs 1 per sheet. A wrong row costs 100/16 and a declined row 30/16.

| Policy | Mean cost | Rows answered | Correct rows | Wrong rows | Accuracy on answers | Sheets with any answered error | Mean questions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local, row by row | 13.22 | 75.8% | 3,744,967 | 230,540 | 94.20% | 26.9% | 1.57 |
| Whole sheet | 15.04 | 78.4% | 3,752,146 | 360,798 | 91.23% | 33.0% | 1.69 |
| Random rows, same counts | 16.47 | 75.8% | 3,574,610 | 400,897 | 89.92% | 45.9% | 1.57 |
| Agreement rule | 15.79 | 85.0% | 3,944,635 | 511,302 | 88.53% | 39.3% | 1.53 |
| Always answer | 18.90 | 100.0% | 4,364,866 | 878,014 | 83.25% | 53.8% | 2.15 |
| Always decline | 30.00 | 0.0% | 0 | 0 | – | 0.0% | 0.00 |
| Local without context feature | 13.21 | 75.9% | 3,746,839 | 229,886 | 94.22% | 26.3% | 1.58 |
| Local, fixed questions | 14.09 | 74.7% | 3,658,470 | 257,993 | 93.41% | 30.1% | 1.58 |
| Whole, fixed questions | 16.16 | 81.5% | 3,822,641 | 449,759 | 89.47% | 37.9% | 2.02 |

Positive gains mean lower cost for the first policy.

| Comparison | Cost gain | Blocks won of 128 |
|---|---:|---:|
| Local against whole | +1.820 ± 0.015 | 128 |
| Local against random rows | +3.249 ± 0.015 | 128 |
| Local against agreement rule | +2.566 ± 0.015 | 128 |
| Local against always answer | +5.674 ± 0.019 | 128 |
| Local against always decline | +16.779 ± 0.018 | 128 |
| Local against no context feature | −0.012 ± 0.006 | 53 |
| Local learned stop against fixed | +0.868 ± 0.011 | 128 |
| Whole learned stop against fixed | +1.114 ± 0.014 | 128 |

- **The context feature showed no benefit.** Removing it changed cost by less than two standard errors.
- **Learned stopping helped both policies** compared with a fixed number of questions.

## By condition

| Condition | Sheets | Local cost | Whole cost | Local's gain | Answered, local / whole | Accuracy, local / whole |
|---|---:|---:|---:|---:|---:|---:|
| Known recipe, clean | 32,768 | 2.42 | 1.72 | −0.70 ± 0.01 | 96.8% / 99.9% | 99.96% / 99.68% |
| Extended recipe, clean | 32,768 | 2.57 | 2.63 | +0.05 ± 0.03 | 96.3% / 99.9% | 99.90% / 98.81% |
| One false example | 32,768 | 3.66 | 3.77 | +0.10 ± 0.02 | 98.6% / 100.0% | 97.96% / 97.45% |
| Noisy readings | 32,768 | 10.08 | 10.51 | +0.43 ± 0.06 | 83.6% / 88.8% | 95.93% / 94.23% |
| Single-row exception | 32,768 | 4.38 | 3.93 | −0.45 ± 0.01 | 97.3% / 100.0% | 97.76% / 97.41% |
| Indistinguishable twins | 65,536 | 16.94 | 23.57 | +6.63 ± 0.03 | 54.3% / 65.1% | 98.20% / 83.47% |
| Average | 32,768 | 29.45 | 31.91 | +2.46 ± 0.07 | 49.1% / 42.9% | 73.65% / 69.26% |
| Median | 32,768 | 17.93 | 19.60 | +1.67 ± 0.04 | 88.1% / 93.6% | 85.83% / 83.36% |
| Modular difference | 32,768 | 27.83 | 29.20 | +1.37 ± 0.06 | 40.0% / 29.2% | 77.76% / 76.90% |

- **Clean known recipes:** local declined 3.2% of rows the whole-sheet policy mostly got right, so it cost more despite fewer mistakes.
- **Unfamiliar operations stayed hard.** Local answered 59.0% of rows at 80.63% accuracy, and 63.4% of those sheets contained an answered error, against 50.6% for whole. On modular difference it made more mistakes than whole because it answered more rows.

## Twins

Each pair looks identical to the learner but differs on some hidden rows. Every policy took identical actions on both members, and at least half the accepted differing rows were wrong, as they must be.

| Policy | Differing rows answered | Wrong | Agreeing rows answered | Wrong |
|---|---:|---:|---:|---:|
| Local, row by row | 19,650 of 479,964 | 10,004 | 549,394 of 568,612 | 222 |
| Whole sheet | 204,200 of 479,964 | 106,654 | 478,488 of 568,612 | 6,198 |
| Agreement rule | 94,700 of 479,964 | 48,588 | 532,706 of 568,612 | 2,642 |

Local declined 95.9% of the differing rows and answered 96.6% of the agreeing ones. This is the clearest sign that it finds the uncertain rows, and it is a case built to have them.

## Exact formulas

This separate audit charges 100 for any incorrect full submission and 30 for a partial or empty answer.

| Policy | Full / partial / empty | Exact submissions | Exact when submitted | Mean formula cost |
|---|---:|---:|---:|---:|
| Local, row by row | 39.6% / 56.8% / 3.6% | 73,745 | 56.9% | 36.77 |
| Whole sheet | 78.4% / 0.0% / 21.6% | 115,472 | 44.9% | 51.37 |
| Random rows, same counts | 39.6% / 56.8% / 3.6% | 73,745 | 56.9% | 36.77 |
| Agreement rule | 47.9% / 51.5% / 0.6% | 70,792 | 45.1% | 43.46 |
| Always answer | 100.0% / 0.0% / 0.0% | 119,594 | 36.5% | 65.65 |
| Always decline | 0.0% / 0.0% / 100.0% | 0 | – | 30.00 |
| Local without context feature | 40.5% / 55.0% / 4.5% | 75,093 | 56.6% | 37.03 |
| Local, fixed questions | 34.9% / 62.3% / 2.8% | 66,861 | 58.4% | 35.61 |
| Whole, fixed questions | 81.5% / 0.0% / 18.5% | 111,422 | 41.7% | 55.06 |

**A low row cost does not mean a working formula.** Only 56.9% of local's full submissions were exact on all 64 rows. By this measure local cost 36.77, worse than the 30 for always declining.

## Calibration

Over every proposed row at local's stop, the Brier score was 0.0956. In the lowest-risk band (under 10%), 64% of rows, the average predicted risk was 1.89% and the actual error rate 2.82%. The model was somewhat overconfident up to about 40% risk and too cautious above 60%.

## Run

| | |
|---|---|
| Status | complete, 128 of 128 blocks |
| Code | `b8e2f4d9f8d487a54543a80decf27e953ed9ff2d` |
| Tests | 30 row, 27 bound and 20 trust tests passed, none skipped |
| CPU and CUDA smoke comparison | 56,112 integers identical, reference digest matched |
| CPU replay after the run | Blocks 8, 17, 43 and 12, drawn at random, matched every digest and score |
| Timing block | 0.295 s, 868 books per second per condition, 24,311 tasks per second |
| Time | 43 s from the start of smoke, 110 s estimated for the full stage |
| Peak memory | 176 MiB CUDA reserved, 1,191 MiB host |

No other study was running. The run used a separate checkout with its own lock file. The replay ran on the same machine, so a replay elsewhere is still worthwhile.

## Limits

- The size of the gain depends on this mix of conditions, especially the share of twins, and on the 100 and 30 point costs.
- The equal-coverage comparison ranks a whole test block at once. It is a diagnostic, not a policy that could be deployed sheet by sheet.
- Everything here is simulated, with one library of recipes and three unfamiliar operations.
