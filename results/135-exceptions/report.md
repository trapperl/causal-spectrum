# 135 · Recognizing exceptions to a general rule

**Missed one of seven required checks.** The spatial rule reduced 16-step forecast errors by **40.23%** on single exceptions and **15.06%** on scattered exceptions. On 6 × 6 patches it increased errors by **2.90%**, exceeding the 1% cap. The detector recognized 4,095 of 4,096 patches. The loss came from how the model completed the map after recognizing the cluster.

[Protocol](protocol.md) · [Frozen code and pilot](https://github.com/trapperl/causal-spectrum/commit/5dba20b1f825f178a42a54f6f9b4ef0b07f4e981) · [Scores](summary.json) · [Reference replay](audit.json) · [Timing](cost.json)

## What the model saw

[134](../134-adaptive/report.md) used strong evidence for a shared relationship between horizontal and vertical signs only while every measured pair agreed. One exception could disable this assumption across the board. Here we kept 134's exact choice of observation and shared all readings among six completion strategies. The model still got one extra board with 144 new directions. We supplied the new decision rule and reused the frozen 5,724-byte table.

After the extra observation, compare the two signs at each site where both were measured. If at least 16 sites are paired and a nonzero minority accounts for at most one eighth of them, estimate how often the majority relationship fails. Use this frequency as the error rate of a board-wide default. Keep every measured sign. On all other worlds keep 134 unchanged.

To detect a cluster, count pairs of minority sites within three cells of each other in both coordinates, including across the seams. Compare this count with the exact mean and variance for a random subset of the observed sites. When the count exceeds the mean by more than three standard deviations, keep 134's learned predictions near the minority sites and use the default elsewhere. The [integer calculation](../../binary/geometry135.py) is exact for its reference distribution. The placement adapts to observations, so the threshold is a heuristic.

![Matched practice examples with 10 observed exceptions among 166 paired sites on each board](clusters.svg)

This practice pair shows why arrangement matters. Ten observed exceptions yielded four nearby pairs on one board and thirty on the other. Blue rings reveal sites hidden from the model.

## Main results

There were 4,096 worlds per stream. Errors are incorrect cells over 16 self-fed steps, out of 9,216 per world. Positive gains favor 135. Each ± value is one standard error over paired worlds. Perfect paths have zero incorrect cells.

| World type | 134 errors | 135 errors | Errors avoided ± SE | Reduction | Perfect paths, 134 → 135 |
|---|---:|---:|---:|---:|---:|
| Single exception | 124.86 | 74.63 | +50.23 ± 1.78 | 40.23% | 687 → 1,232 |
| 36 scattered | 878.47 | 746.18 | +132.29 ± 1.94 | 15.06% | 0 → 0 |
| 36 in one patch | 279.85 | 287.96 | −8.10 ± 1.44 | **−2.90%** | 95 → 99 |
| Familiar | 629.04 | 629.04 | 0 ± 0 | 0% | 737 → 737 |
| Irregular transfer | 563.69 | 563.69 | 0 ± 0 | 0% | 2 → 2 |

The new rule never activated on the familiar or irregular transfer streams. All their predicted maps were identical to 134's. The two preservation checks passed through exact agreement. The patch check failed despite four more perfect paths and 368 fewer wrong direction bits in aggregate. Mean error was the frozen criterion.

### Four required gains

All four required reductions exceeded two paired standard errors. The remaining three checks were sample caps on errors versus 134 for familiar, transfer and patch worlds. A miss on any check ends the main test as a failure.

| Stream and control | Gain ± SE | Wins / ties / losses for spatial |
|---|---:|---:|
| Single vs 134 | +50.23 ± 1.78 | 1,090 / 2,974 / 32 |
| Scattered vs 134 | +132.29 ± 1.94 | 3,548 / 35 / 513 |
| Scattered vs always keeping local neighborhoods | +99.91 ± 1.67 | 3,406 / 132 / 558 |
| Patch vs count alone | +109.56 ± 1.56 | 3,567 / 44 / 485 |

## Why a single exception mattered

| When both signs at the exception became known | Worlds | 134 errors | 135 errors | Perfect paths, 134 → 135 |
|---|---:|---:|---:|---:|
| During calibration | 749 | 184.27 | 107.13 | 73 → 237 |
| On the extra board | 578 | 286.57 | 30.55 | 16 → 397 |
| Never | 2,769 | 75.03 | 75.03 | 598 → 598 |

The largest change came when the extra observation first contradicted the default. On exactly those 578 worlds the new completion saved **256.02 ± 6.76 errors per world**, an 89.34% reduction. The physical observations were identical. This comparison isolates how the two decoders used the contradiction. Comparing the three rows to each other would mix different worlds.

Both methods made 2,769 direction mistakes at the exceptional site across the single stream. Errors at all other sites fell from **12,213 to 5,923**. This locates the gain in preserving the rest of the map. In the full single stream, 548 imperfect paths became perfect and three perfect paths became imperfect.

## Why the patch test failed

Each scattered world shares its base field, sign relationship, calibration boards, simulated futures and private forecast with a patch world. Both have 36 exceptions. Moving the exceptions can change the observed replies and the extra question. Within each world every strategy sees the same answers.

| Completion strategy | Single | Scattered | Patch |
|---|---:|---:|---:|
| Original 134 | 124.86 | 878.47 | 279.85 |
| Count only | 74.63 | 745.12 | 397.52 |
| Always retain 134 near exceptions | 84.52 | 846.09 | 287.90 |
| **Spatial, primary** | **74.63** | **746.18** | **287.96** |
| Nearest-witness vote | 74.63 | 764.33 | 310.18 |
| Return to 134 across the board on a cluster | 74.63 | 746.71 | 279.85 |

The spatial strategy used neighborhoods on **4,095 patch worlds and 51 scattered worlds**. In 4,045 matched pairs it used neighborhoods only on the patch side. The gain of always using neighborhoods over count alone was 210.60 ± 2.26 errors greater on patches than on scattered worlds. This comparison accounts for the shared base draws.

The predeclared fallback uses the very same detector and restores 134 across the entire board when it sees a cluster. On the 4,095 flagged patch worlds, the spatial rule made **33,208 more errors** than that fallback. On the single unflagged patch the two rules coincided and saved 18 errors over 134. This accounts for the full 33,190 excess errors. Changing the prediction outside the detected neighborhoods was costly even though the geometry test usually chose the intended branch.

The fallback retained a 40.23% reduction on single exceptions and 15.00% on scattered exceptions. Its patch total was 1,146,262 versus 1,146,280 for 134. This was a secondary comparison. It provides a candidate for independent replication and leaves the registered result unchanged.

## CPU cost and replay

The scored run used one visible CPU on an AMD EPYC 9V74 host, Linux x86-64, Python 3.12.16 and NumPy 2.3.5. It took 77.9 seconds with peak process memory of 53.4 MiB. This includes all six completions and their forecasts on 20,480 world instances. There were 16,384 independent base draws because the scattered and patch streams were matched. No GPU was used.

The [post-score timing check](../../binary/cost135.py) ran each completion separately on 128 practice cases per stream. It timed only the step from decoded observations to the predicted map. It excluded observation selection, reading, trajectory simulation and scoring. Both single-case outputs and the batched spatial implementation reproduced the corresponding frozen predictions. The last column takes the median of the paired differences.

| Practice stream | 134 median, ms | 135 median, ms | Median extra, ms |
|---|---:|---:|---:|
| Single | 0.254 | 0.392 | 0.074 |
| Scattered | 0.268 | 0.630 | 0.320 |
| Patch | 0.383 | 1.386 | 0.842 |
| Familiar | 0.360 | 0.657 | 0.046 |
| Transfer | 0.257 | 0.311 | 0.043 |

All 16 new tests and 52 regression tests passed. The [reference replay](audit.json) took 139.1 seconds and reproduced the full result digest. It rebuilt the observation from both 134 controls, used pairwise distances and exact subset counts for the graph, checked the two spatial calculations independently and scored with the unpacked forecast graph. It shares the generator, table, coupling and scoring definitions. See the [reproduction commands](protocol.md#practice-and-replay). Run `python binary/cost135.py` separately for the ancillary timing check. Wall times vary.

Result SHA-256 `ecf97c7ceb3abc46929dd03998fc615f8cd9276e15c03e02c14b137527725419`

## Limits and next test

The uncertainty estimates cover variation across worlds for one frozen table. Only one patch size and shape was tested. The thresholds, geometry and exception policy were supplied by the experimenters. Inference used Boolean and integer operations. Generation and statistical reporting used floating point.

A next experiment could make the whole-board fallback the primary candidate and test it on new seeds, several small clusters, thin bands and irregular boundaries. Match the number of exceptions within each comparison. The question is whether the detector still identifies when to trust the original decoder as the shape changes.
