# 020 · Can the pilot learn when a probe is worth its cost?

**The full claim fails.** The learned rule beat probing at every alarm and beat a coin flip. It did not beat simply never probing. It lost to that when changes were rapid and beat it when old physics came back.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Changing worlds on target, learned over hybrid | −0.26 ± 0.30 | Inconclusive |
| Changing worlds on target, learned over memory | +7.54 ± 0.36 | Supported |
| Changing worlds on target, learned over random | +2.49 ± 0.43 | Supported |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

Half the worlds change rapidly to new physics and half return to earlier physics. A quarter of each half never change. In separate training flights, each alarm was split into two matched copies, one probing and one not, and the rule learned which did better over the next 16 commands. The rule was then frozen.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/020-learned-curiosity.md) · [Design](../../binary/INQUIRY.md)

## Results

| | On target, changing worlds | On target, rapid changes | On target, recurring changes | On target, stable worlds | On target after last three changes |
|---|---:|---:|---:|---:|---:|
| Learned: decides whether to probe | 34.27% | 32.17% | 36.36% | 74.82% | 18.84% |
| Hybrid: recall while flying, never probes | 34.53% | 33.94% | 35.11% | 74.82% | 18.12% |
| Memory: probes plus recall | 26.73% | 15.24% | 38.22% | 74.82% | 15.33% |
| Random: probes by coin flip | 31.77% | 28.19% | 35.35% | 74.82% | 16.21% |

| | Free time | Next-step forecasts within 0.25 | Targets reached | Ever recalled correctly | Ever recalled wrongly |
|---|---:|---:|---:|---:|---:|
| Learned: decides whether to probe | 91.49% | 69.14% | 87.83% | 48.70% | 1.04% |
| Hybrid: recall while flying, never probes | 100% | 67.10% | 88.61% | 48.70% | 1.82% |
| Memory: probes plus recall | 61.79% | 76.51% | 75.91% | 50.00% | 0.26% |
| Random: probes by coin flip | 88.81% | 69.34% | 85.16% | 49.22% | 1.56% |

| Rapid or recurring | Learned − hybrid | Learned − memory | Learned − random |
|---|---:|---:|---:|
| Rapid | −1.77 ± 0.52 | +16.93 ± 0.59 | +3.98 ± 0.74 |
| Recurring | +1.25 ± 0.38 | −1.86 ± 0.41 | +1.01 ± 0.28 |

- **No single habit won everywhere.** Never probing was best under rapid change and always probing was best with recurrence. The learned rule landed between them in both.
- It spent 8.51% of commands in changing worlds on probes, against 38.21% for memory and 11.19% for the coin. The coin matches the rule's predicted frequency, not its actual number of probes.

## What the rule learned from

| | Block 0 (saved) | All 16 blocks |
|---|---:|---:|
| Paired training alarms | 117 | 117 to 122, 1,903 in total |
| Predicted share of alarms worth probing | 28.2% | 16.9% to 37.0%, mean 27.7% |

The figures for blocks 1 to 15 come from the CPU replay, whose scores matched exactly. Each block trains its own rule on about 119 examples with eight inputs, so the rule may be limited by its small training set.

## All 30 paired comparisons

▼ marks a result significantly worse for the first-named method, ~ marks inconclusive, and the rest are supported gains. For wrong recalls more is worse, so a positive difference is marked ▼. Never-probing pilots always win on free time, by design.

| | learned − hybrid | learned − memory | learned − random |
|---|---:|---:|---:|
| On target, changing worlds | −0.26 ± 0.30 ~ | +7.54 ± 0.36 | +2.49 ± 0.43 |
| On target, stable worlds | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ |
| Free time | −8.51 ± 0.50 ▼ | +29.70 ± 0.53 | +2.67 ± 0.63 |
| Next-step forecasts within 0.25 | +2.03 ± 0.37 | −7.37 ± 0.65 ▼ | −0.20 ± 0.43 ~ |
| On target after last three changes | +0.71 ± 0.45 ~ | +3.50 ± 0.63 | +2.63 ± 0.35 |
| Ever recalled correctly | +0.00 ± 0.54 ~ | −1.30 ± 0.63 ▼ | −0.52 ± 0.64 ~ |
| Ever recalled wrongly | −0.78 ± 0.87 ~ | +0.78 ± 0.57 ~ | −0.52 ± 0.75 ~ |
| Targets reached | −0.78 ± 0.73 ~ | +11.91 ± 1.21 | +2.67 ± 0.87 |
| On target, rapid changes | −1.77 ± 0.52 ▼ | +16.93 ± 0.59 | +3.98 ± 0.74 |
| On target, recurring changes | +1.25 ± 0.38 | −1.86 ± 0.41 ▼ | +1.01 ± 0.28 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `cfdc1c9900b079d2ef85d2c49812e56d1571fc74` |
| Tests | All 41 passed, none skipped, including CUDA. One test run was shared by 019–023, as requested |
| CPU and CUDA smoke comparison | 3,845,000 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 1.73 s, 18.5 worlds per second |
| Time | 37.4 s from the start of smoke, 42 s estimated for the full stage |
| Discovery and rule fitting, CPU | 7.37 s |
| Planning, CUDA, including transfers | 12.29 s, 40% of the time |
| Simulation, vision, online learning and scoring, CPU, including training flights | 11.29 s |
| All blocks | 31.09 s wall, 31.07 s CPU, 16.5 worlds per second |
| Peak memory | 26 MiB CUDA reserved, 815 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- The training flights have the same mix of rapid and recurring worlds as the test.
- Everything is simulated, with simple images.
- No correction was made for multiple comparisons.
