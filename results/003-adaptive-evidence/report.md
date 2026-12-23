# 003 · Adaptive evidence and memory

**Learning when to stop beat the fixed evidence budget in all 320 blocks.** On standard worlds the paired gain was +14.37 ± 0.17 points per episode (± one block standard error). The adaptive policy answered more cases, made fewer mistakes when it answered and used fewer observations.

**A shared sensor fault fooled it completely.** It answered 89.5% of those cases and got 0.17% of the answered bits right.

[Summary](summary.json) · [Smoke](smoke.json) · [Request](../../requests/003-adaptive-evidence.md) · [Design](../../binary/NIGHT.md)

## Standard worlds

Costs are points out of 1,024. Each observation costs 1, each search 16 and declining 352. A fully wrong answer costs 1,024. Each row covers 78,643,200 evaluation episodes.

| Policy | Mean cost | Answered | Accuracy when answered | Mean observations | Opened a search | Adaptive policy's gain |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive stopping | 166.6 | 73.4% | 96.67% | 34.9 | 62.8% | – |
| Fixed budget chosen in development | 181.0 | 72.3% | 95.44% | 38.9 | 66.7% | +14.37 ± 0.17 |
| Fixed at 24 | 195.5 | 64.9% | 94.37% | 24.0 | 66.0% | – |
| Fixed at 48 | 177.4 | 73.8% | 96.47% | 48.0 | 65.9% | – |
| Fixed at 96 | 195.4 | 78.5% | 98.34% | 96.0 | 64.2% | – |
| Adaptive, memory only | 236.8 | 42.8% | 95.66% | 16.4 | 0.0% | +70.20 ± 0.16 |
| Always search at 96 | 263.6 | 100.0% | 85.19% | 96.0 | 100.0% | +97.00 ± 0.16 |
| Always trust memory | 477.9 | 100.0% | 53.33% | 0.0 | 0.0% | +311.25 ± 0.15 |

Development chose a fixed budget of 36 observations in 236 blocks, 48 in 81 and 24 in 3. A constant budget of 48 would have scored slightly better on the evaluation episodes than the chosen budgets. The adaptive policy still cost 10.8 points less than that. This last figure has no paired standard error in the summary.

## Did it search where it should?

| Family | Adaptive cost | Fixed cost | Memory-only cost | Always-search cost | Adaptive answered | Accuracy | Observations | Searched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory still right | 30.6 | 52.5 | 46.5 | 158.4 | 99.6% | 99.72% | 23.3 | 15.1% |
| Memory inverted | 21.9 | 50.1 | 28.9 | 158.4 | 99.7% | 99.99% | 19.4 | 7.4% |
| New combination | 244.4 | 265.3 | 369.6 | 169.0 | 69.4% | 90.52% | 46.2 | 96.6% |
| Local exception | 114.2 | 114.3 | 367.0 | 208.2 | 92.5% | 97.42% | 44.1 | 95.6% |
| Unrelated random answers | 421.9 | 422.7 | 372.1 | 624.0 | 5.9% | 50.00% | 41.6 | 99.2% |

- **Yes, on the main test.** It opened a search on 15.1% of valid memories and 7.4% of inverted ones, against 96.6% of new combinations and 95.6% of exceptions. Valid memories also needed about half the observations.
- **It gave up too often on new combinations.** It declined 30.6% of them. Always searching with 96 observations cost less there, 169.0 against 244.4.
- **It wasted effort on random answers.** It correctly declined 94.1%, but opened a search on 99.2% first. The memory-only policy was cheaper there.
- **It sometimes damaged good memories.** On valid memories, 487,631 of 15,728,640 episodes ended worse than leaving memory alone, mostly by adding an exception that was not there. The fixed budget did this 840,635 times.

## Stress worlds

These use noise of 5%, 15% and 30%, longer exceptions, and a common fault in place of random answers. Each row covers 39,321,600 episodes. Keep these scores separate from the standard ones.

| Policy | Mean cost | Answered | Accuracy when answered | Mean observations | Opened a search | Adaptive policy's gain |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive stopping | 322.6 | 82.0% | 74.41% | 34.0 | 47.7% | – |
| Fixed budget chosen in development | 333.0 | 78.7% | 73.91% | 38.9 | 55.0% | +10.32 ± 0.16 |
| Fixed at 24 | 337.4 | 69.0% | 72.30% | 24.0 | 53.1% | – |
| Fixed at 48 | 337.0 | 81.9% | 74.16% | 48.0 | 53.6% | – |
| Fixed at 96 | 363.6 | 89.4% | 75.74% | 96.0 | 51.2% | – |
| Adaptive, memory only | 342.9 | 61.4% | 69.98% | 18.2 | 0.0% | +20.24 ± 0.22 |
| Always search at 96 | 409.4 | 100.0% | 70.96% | 96.0 | 100.0% | +86.77 ± 0.11 |
| Always trust memory | 330.0 | 100.0% | 67.78% | 0.0 | 0.0% | +7.32 ± 0.10 |

| Family | Adaptive cost | Fixed cost | Memory-only cost | Always-search cost | Adaptive answered | Accuracy | Observations | Searched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Memory still right | 78.1 | 97.0 | 103.3 | 231.9 | 91.8% | 98.78% | 30.2 | 34.4% |
| Memory inverted | 71.1 | 102.3 | 79.1 | 231.9 | 89.5% | 99.83% | 28.0 | 25.6% |
| New combination | 301.3 | 322.1 | 370.0 | 248.6 | 52.9% | 87.87% | 46.3 | 97.5% |
| Local exception | 178.4 | 182.1 | 229.3 | 318.6 | 86.3% | 90.83% | 37.5 | 55.8% |
| Common sensor fault | 984.2 | 961.2 | 932.6 | 1016.1 | 89.5% | 0.17% | 28.0 | 25.6% |

- The adaptive policy beat the fixed budget by +10.32 ± 0.16 points overall, again in all 320 blocks.
- **Common fault and true inversion look identical to the learner.** It takes the same actions on both, so its 99.83% accuracy on inversions comes with near-zero accuracy on faults. More readings from the same sensor cannot separate them. Experiment 004 tests a second source.
- At 30% noise the fixed budget was cheaper, 375.0 against 383.6. That noise level was never used in training.

## Run

| | |
|---|---|
| Status | complete, 320 of 320 blocks |
| Code | `73a5ac296f0494a524fcff5231c19eb020348595` |
| Tests | All 28 passed |
| CPU and CUDA smoke comparison | 3,840 prefixes identical, reference digest matched |
| Timing block | 21.4 s, 34,475 episodes per second |
| Time | 8,468 s from the start of smoke, 8,373 s estimated for the full stage |
| Peak memory | 326 MiB CUDA reserved, 1,073 MiB host |

The run had the GPU to itself for about the first 70 minutes. The repository owner then asked for the queued studies to run at the same time, so 004 to 007 shared the GPU for the rest. That slowed this run and does not affect its scores. The observation and search charges above are simulated effort. They say nothing about GPU time saved.

## Limits

- The full-size blocks have no complete CPU replay. The script checks integer results on the first episode of every search.
- The conclusions depend on the chosen prices and on the equal mix of five families.
