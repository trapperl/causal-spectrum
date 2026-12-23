# 011 · Adaptive world model

**All four claims are supported.** Every one of the 14 required gains was positive in all 16 blocks. Gains are percentage points, ± one paired block standard error.

| Claim | Smallest required gain | Result |
|---|---|---|
| Choosing each rule's form from data generalizes | +22.22 ± 0.32, against one choice per world | Supported |
| History recovers hidden lamps | +58.05 ± 0.36, against the last reading of each lamp | Supported |
| Planning past one press helps | +3.80 ± 0.04, with two lamps visible | Supported |
| Forecasts help a frozen JEPA head | +75.72 ± 0.20, against another world's forecasts | Supported |

**The extra JEPA head costs accuracy.** Decoding the lamps and asking the world model directly scored 94.72%. Adding the trained head on top scored 87.64%, a change of −7.08 ± 0.12. The world model does the predicting here, and the JEPA serves to read the lamps from the images.

[Summary](summary.json) · [Smoke](smoke.json) · [World model](model.json) · [Request](../../requests/011-adaptive-world.md) · [Design](../../binary/BRIDGE.md)

## 1. Choosing the form of each rule

1,024 worlds mix five kinds of rule. Each model trains on 256 transitions with 5% of the answer bits flipped. "New settings" are four switch settings never seen in training. "Exact" means all four lamps right.

| Model | New settings, exact | Bits | Familiar settings, exact | Bits | Adaptive's exact gain, new settings |
|---|---:|---:|---:|---:|---:|
| Order 1, 1 term | 17.90% | 64.79% | 23.94% | 69.61% | +71.21 ± 0.30 |
| Order 1, 4 terms | 29.18% | 73.35% | 35.69% | 77.18% | +59.93 ± 0.36 |
| Order 2, 1 term | 31.94% | 75.03% | 41.05% | 79.88% | +57.17 ± 0.29 |
| Order 2, 4 terms | 44.73% | 81.50% | 56.73% | 86.63% | +44.38 ± 0.29 |
| Order 3, 1 term | 59.20% | 87.54% | 65.85% | 89.97% | +29.91 ± 0.29 |
| Order 3, 4 terms | 65.69% | 89.44% | 85.42% | 95.95% | +23.42 ± 0.38 |
| One choice per world | 66.89% | 90.11% | 80.67% | 94.61% | +22.22 ± 0.32 |
| **Adaptive, one choice per rule** | 89.11% | 97.13% | 94.72% | 98.65% | – |

**What it chose.** Each row shows how often one kind of rule received each form.

| True rule | order 1, 1 term | order 1, 4 terms | order 2, 1 term | order 2, 4 terms | order 3, 1 term | order 3, 4 terms |
|---|---:|---:|---:|---:|---:|---:|
| Single input | 99.3% | 0.1% | 0.0% | 0.2% | 0.0% | 0.3% |
| Pair parity | 0.0% | 0.0% | 99.3% | 0.4% | 0.0% | 0.3% |
| Two-input AND | 1.2% | 42.6% | 0.2% | 52.4% | 0.0% | 3.6% |
| Triple parity | 0.0% | 0.0% | 0.0% | 0.0% | 99.8% | 0.2% |
| Three-input majority | 1.5% | 56.9% | 0.0% | 4.1% | 0.6% | 37.0% |

Single inputs and parities almost always got the matching form. AND and majority rules were often given order 1 with four terms. That is not necessarily a mistake, since a weighted vote of single inputs can reproduce both exactly.

## 2. Tracking hidden lamps

Only two random lamps are visible at each reading. Each method estimates all four after 16 presses, at new switch settings. The filter's gain is on exact recovery with clean readings.

| Method | Clean, exact | Bits | 10% noise, exact | Bits | Filter's gain |
|---|---:|---:|---:|---:|---:|
| **Filter with the learned model** | 86.92% | 96.10% | 75.11% | 90.50% | – |
| Current reading only | 24.99% | 75.00% | 20.24% | 69.98% | +61.92 ± 0.34 |
| Last reading of each lamp | 28.87% | 76.59% | 22.68% | 71.31% | +58.05 ± 0.36 |
| Filter with another world's model | 24.94% | 74.99% | 10.10% | 56.95% | +61.98 ± 0.31 |
| Filter with the true rules | 100.00% | 100.00% | 99.84% | 99.93% | −13.08 ± 0.39 |

With the true rules the same filter is perfect on clean readings, so the remaining errors come from the learned model. With noise, using another world's model was worse than using no model.

**Forecasting without any readings** still drifts. Exact accuracy was 89.01% after 1 press, 74.84% after 4, 67.45% after 8 and 62.47% after 16.

## 3. Planning 16 presses

Each press should match a target pattern known in advance. Some targets cannot be reached, so even perfect knowledge falls short of 100%.

| Policy | Lamps matched | All four matched |
|---|---:|---:|
| Perfect knowledge of the rules | 80.68% | 38.35% |
| **Plan ahead, learned model** | 77.68% | 33.27% |
| Greedy, learned model | 73.34% | 21.64% |
| Plan ahead without looking again | 72.23% | 28.11% |
| Random buttons | 50.06% | 6.31% |
| **Plan ahead, two lamps visible** | 75.04% | 30.24% |
| Greedy, two lamps visible | 71.24% | 20.09% |
| Last reading of each lamp, two visible | 59.40% | 12.97% |

- Planning ahead gained +4.33 ± 0.04 on lamps matched over the greedy policy, and +11.63 ± 0.10 on full matches.
- With two lamps visible, the gains were +3.80 ± 0.04 and +10.15 ± 0.11. Hiding two lamps cost the planner 2.64 ± 0.04.
- Perfect knowledge was 3.01 ± 0.08 better than the learned model on lamps matched.

## 4. Attaching to the JEPA

Each block trained one JEPA from scratch and froze it. Results are exact / bits, on test layouts and familiar switch settings.

| Method | Full cue | Quarter contrast | No cue |
|---|---:|---:|---:|
| JEPA head alone | 10.55% / 56.69% | 9.06% / 54.60% | 8.04% / 53.06% |
| JEPA head with forecasts | 87.64% / 96.73% | 72.90% / 92.14% | 10.64% / 54.85% |
| JEPA head with another world's forecasts | 11.92% / 58.49% | 9.99% / 56.17% | 8.00% / 53.02% |
| Decoded lamps, no forecasts | 12.15% / 58.53% | 12.10% / 58.46% | 8.28% / 53.34% |
| **Decode, then use the world model directly** | 94.72% / 98.65% | 92.69% / 97.80% | 11.96% / 55.53% |

| Reading the current lamps from the JEPA | Full cue | Quarter contrast | No cue |
|---|---:|---:|---:|
| Exact | 100.00% | 97.62% | 6.29% |

- **Lamp reading was perfect with a full cue.** That makes the direct route identical in accuracy to the world model alone on the same inputs (94.72%).
- **The head was more fragile with dim images.** The direct route lost 2.03 points and the head 14.74. There the head trailed the direct route by 19.79 ± 0.18.
- **With no cue nothing works well,** as expected. The images no longer show the lamps.
- **The heads are linear.** They cannot combine lamps and switches the way these rules do, which limits the head alone. A stronger head might need the forecasts less.

## Cost

| | |
|---|---|
| Computer time for all blocks | 44.27 s wall, 44.25 s CPU |
| JEPA training, on the CPU | 35.75 s (81%), 16 models, 5,120 updates, 6.98 ms each |
| JEPA decoding, heads and evaluation, on the CPU | 3.74 s |
| Tracking and planning, on the CPU | 3.20 s |
| World model fits, on the GPU | 0.48 s for 15,360 fits |
| World model forecasts, on the GPU | 0.76 s |
| Choosing forms, on the CPU | 0.08 s |
| Throughput | 23.1 worlds per second, or 20.1 including smoke and pauses |
| Model sizes | World model 517 bytes as compact JSON. JEPA 1,009,088 trainable parameters |

**The GPU did only 3% of the work by time.** This run says nothing about how fast the JEPA would train on a GPU.

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks |
| Code | `f0ef53cc82e4df6e26a02ecf837548011c3790a9` |
| Tests | 42 bridge tests and 5 original JEPA tests passed, none skipped |
| CPU and CUDA smoke comparison | 38,400 integers identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched**, including the exported model. Every neural score was identical, with no use of the 1-point allowance |
| Timing block | 2.65 s, 24.1 worlds per second |
| Time | 50.9 s from the start of smoke, 59 s estimated for the full stage |
| Peak memory | 26 MiB CUDA reserved, 1,114 MiB host |

No other study was running. The run used a separate checkout with its own lock file. The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile. The JEPA attachment stays local.

## Limits

- Every rule here fits one of the forms the model can choose. Rules of four or more inputs were not tested.
- The JEPA reads four lamps from small synthetic images made for this repository, with labels used to decode them. This does not show learning from unlabelled video.
- The filter was told the noise rate, and the switches and actions were always visible.
- The JEPA test used familiar switch settings. The combined system was not tested on new ones.
- There are only 16 independent blocks, though all agreed on every required gain. No correction was made for multiple comparisons.
