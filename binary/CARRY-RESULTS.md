# 061–063 · What previous experience bought us

[Plans](CARRY.md) · [Peer review](carry-results/review.json) · [Timing method](CARRY-COST.md) · [Next study](DIRECT.md)

**The learner needed only two calibration bodies in a new family to match the 17-body first-swing count outside the training range.** Separately, reducing each sensor reading to a single bit made the next motion much harder to predict. The way we store those bits affects speed. The decision about which information to keep affects accuracy.

## 061 · Transfer the scaling rule

[Host report](../results/061-transfer-families/report.md) · [Paired outcomes](../results/061-transfer-families/evidence.json)

Each block started with 51 training bodies across three families. The learner retained how equation coefficients changed with length. Two more bodies let it calibrate those relationships for a new load and new friction. It received the target lengths before launch and had no target practice.

| Calibration bodies in the new family | Settled with prior experience, of 96 | Settled from scratch, of 96 |
|---|---:|---:|
| 0 | 26 | — |
| 1 | 72 | 2 |
| 2 | **79** | 9 |
| 4 | 80 | 53 |
| 17 | — | **79** |

The one-body comparison uses the single new equation unchanged. The two-body transfer and 17-body benchmark both settled 78 targets, each alone settled one, and both missed 16. Across all geometries they settled 110 and 111 of 128. Transfer met the prespecified settlement, forecast and overspeed margins. The savings concern new-family calibration. The 51 earlier training histories still cost time.

## 062 · One bit per reading lost predictive information

[Host report and timings](../results/062-hidden-properties/report.md) · [Paired outcomes](../results/062-hidden-properties/evidence.json)

After four short pushes, the learner compared each new body's responses with 4,096 labeled examples. It estimated both lengths, tip mass and two friction coefficients. The evaluator then used the simulator's equations with those estimates to predict a fifth movement.

| Test on 2,048 new bodies | One bit per reading | Full readings |
|---|---:|---:|
| All five estimates within 15% of their range widths | 666 (32.52%) | 907 (44.29%) |
| Both rate forecasts within 10% relative RMS error | 1,271 (62.06%) | 2,009 (98.10%) |

Binary retrieval beat shuffled labels and the midpoint guess and passed both planned thresholds. The forecast gap was 36.04 ± 1.01 percentage points in favor of full readings. On 743 targets only the full readings passed. On five only the binary readings passed. This tests one median threshold per reading. It leaves open how much a richer integer encoding could recover.

### Matching the same bits on the RTX 4090 host

| Exact matching method | 1 target, ms | 128 targets, ms |
|---|---:|---:|
| Original integer scoring | 2.236 | 324.708 |
| Signed float32 matrix multiplication | 0.307 | 14.371 |
| Packed bits on CPU | **0.198** | 14.975 |
| Packed bits on GPU | 0.501 | **14.319** |

These are host-reported medians of seven trials on one separate development library. All four methods produced identical match costs. Packed GPU and matrix multiplication were only 0.052 ms apart in the batch. There is no clear speed advantage between them here. Packed storage used 32 bytes per training body's four keys versus 768 for float32, excluding labels and work buffers. A separate linear predictor took 0.642 ms for 128 targets and passed 60 of 128 forecasts, compared with 86 for exact retrieval. This small timing check cannot establish relative accuracy or energy use.

## 063 · Choosing the next push helped identification

[Host report](../results/063-adaptive-probes/report.md) · [Paired outcomes](../results/063-adaptive-probes/evidence.json)

After two pushes, the adaptive learner identified all five properties on 641 of 2,048 targets. Giving each target the previous target's entire sequence preserved the mix of actions and reduced the count to 574. The gain was 3.27 ± 0.77 points. Fixed and random schedules scored 575 and 584. The corresponding forecast gain over reassigned sequences was 2.73 ± 1.53 points, inconclusive under the study rule.

Two chosen pushes met the five-point margin against four fixed pushes for identification. They missed it for forecasting, with 1,140 passes versus 1,268. These tests allowed resets and used a fresh library per block. A direct world model would have to predict future observations from history and proposed actions without the evaluator supplying its equations.

## Checks

Differences show one paired standard error across 16 independent blocks per study. The exploratory decision rule required a gain larger than two such errors, without adjustment for multiple comparisons.

The host reproduced block zero in each study. The independent CPU check verified the published outcomes in all 48 blocks, recomputed 254 totals and 210 paired comparisons, and replayed only blocks 8, 15 and 7 in study order. All sampled counts and all 18,326 recorded outcome bits matched, including the repeated comparison columns. The separate GPU timing check was not repeated.
