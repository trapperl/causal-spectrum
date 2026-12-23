# 010 · World model

**Both claims are supported.** All four required gains were positive in every one of the 64 blocks. Gains are percentage points of exact answers, ± one paired block standard error.

| Claim | Comparison | Gain |
|---|---|---:|
| Predictive control | Forecasts against the nearest stored example | +48.49 ± 0.06 |
| | Planned two-press routes against random routes | +73.71 ± 0.17 |
| Attachment to a second model | Alarm classifier with forecasts against without | +24.77 ± 0.06 |
| | With the right world's forecasts against another world's | +24.25 ± 0.07 |

**The model's assumptions matched these worlds.** Every lamp rule used at most two inputs, which is exactly what the model looks for. When rules used three inputs, the default model fell to 9.03%. The host was a small linear classifier. Nothing here tests a JEPA or an LLM.

[Summary](summary.json) · [Smoke](smoke.json) · [Trained model](model.json) · [Request](../../requests/010-world-model.md) · [Design](../../binary/WORLD.md)

## The ten tests

8,192 worlds, each with fresh models trained from scratch. "Exact" means all four lamps right. The default model trains on 64 examples per button. Tests 1–5, 8 and 9 each score 2,097,152 withheld one-step cases.

### 1. Forecasting withheld states

| Method | Exact | Bits right |
|---|---:|---:|
| Learned model | 97.69% | 99.38% |
| Nearest stored example | 49.20% | 83.60% |
| Assume nothing changes | 6.27% | 50.03% |

### 2. How much data it needs

| Examples per button | Exact | Bits right |
|---|---:|---:|
| 8 | 35.71% | 75.45% |
| 16 | 50.53% | 83.08% |
| 32 | 73.44% | 91.96% |
| 64 | 97.69% | 99.38% |
| 128 | 99.98% | 99.99% |

Doubling from 32 to 64 examples gained the most, +24.26 ± 0.08.

### 3. How many inputs a rule may combine

| Largest interaction allowed | Exact | Bits right |
|---|---:|---:|
| 1 | 52.70% | 85.38% |
| 2 (default) | 97.69% | 99.38% |
| 3 | 95.11% | 98.58% |

Allowing three inputs cost 2.58 ± 0.03 here, because no rule needed them.

### 4. Wrong training labels

| Training bits flipped | Exact | Bits right |
|---|---:|---:|
| None | 97.69% | 99.38% |
| 10% | 82.71% | 95.26% |
| 20% | 57.07% | 86.73% |

### 5. Answering only when confident

Each row answers half the cases. The model picks them by the size of its weakest vote.

| Training labels | Confident half | Random half, expected | Gain |
|---|---:|---:|---:|
| 20% flipped | 73.78% | 57.07% | +16.71 ± 0.06 |
| Clean | 99.998% | 97.69% | +2.31 ± 0.03 |

With clean labels the confident half contained 16 errors in 1,048,576 answers.

### 6. Running on its own forecasts

These use switch settings never seen in training.

| Step | Exact | Bits right |
|---|---:|---:|
| 1 | 88.86% | 96.88% |
| 2 | 83.11% | 94.24% |
| 4 | 76.59% | 90.80% |
| 8 | 70.92% | 87.59% |
| 8, given the true state before the last step | 88.92% | 96.90% |

New switch settings are harder than new lamp states alone: 88.86% on the first step against 97.69% in test 1. Errors then build up. Correcting the state before the last step recovered +18.00 ± 0.16.

### 7. Reaching a goal in two presses

| Planner | Goals reached |
|---|---:|
| Learned model | 86.29% |
| Random pair of buttons | 12.54% |

524,061 of 524,288 starts (99.96%) had a goal needing two presses. The paired gain at the top counts the other 227 starts as zero.

### 8. Refitting after a rule changes

| Case | Refit | Not refit | Gain |
|---|---:|---:|---:|
| All four lamps, one rule changed | 97.68% | 73.39% | +24.28 ± 0.04 |
| The changed lamp only | 99.37% | 0.59% | +98.78 ± 0.05 |
| All four lamps, nothing changed | 97.68% | 97.69% | −0.01 ± 0.05 |

The refit was scheduled, so the model did not detect the change itself. It used 512 training examples in total against 256. With nothing changed, refitting made no clear difference.

### 9. Rules the model cannot express

Every rule here combines three inputs.

| Largest interaction allowed | Exact | Bits right |
|---|---:|---:|
| 2 (default) | 9.03% | 48.07% |
| 3 | 97.33% | 99.14% |

The default model did no better than guessing each bit. Allowing three inputs fixed it.

### 10. Helping a second model

A small classifier predicts a hidden alarm that depends on three of the next lamp states.

| Classifier | Alarm accuracy |
|---|---:|
| On its own | 63.40% |
| With this world's forecasts | 88.17% |
| With another world's forecasts | 63.92% |

The classifier alone sees the current state and the same alarm labels, but not the 256 transitions used to train the world model. The alarm depends directly on the quantity the world model forecasts, so this is a favorable case.

## Cost

| | |
|---|---|
| Models fitted | 106,496 (13 per world) in 1.60 s |
| All inference | 1.76 s |
| Default fit (`fit_64`), batched on the GPU | 102.0 ms total, 12.5 µs per world |
| Default inference (`inference_64`), 1,024 inputs per world | 125.6 ms total, 15.3 µs per world |
| Alarm classifier, on the CPU | 1.92 s |
| Block compute time, wall and CPU | 10.84 s and 10.83 s |
| Throughput | 756 worlds per second, or 529 including smoke and pauses |
| Saved model | 572 bytes as compact JSON, digest `25e4442009e497547da9393f5c173d981cb8185a4689bfb02a5c4c4c026cb98b` |

**One model on its own needs no GPU.** On this computer's CPU, one fit took 55 µs median (75 µs at the 95th percentile) and one prediction 26 µs (40 µs), over 101 repetitions of `world_dev.py`. The per-world figures above are shares of a batch of 128, not the wait for a single answer.

**The GPU helped only a little.** For a batch of 128 worlds, one CPU thread took 3.5–3.7 ms to fit and 6.1–7.6 ms to infer on the two development blocks. The GPU averaged 1.6 and 2.0 ms. Whole blocks took 0.24–0.26 s on the CPU against 0.17 s, since simulation, scoring and the alarm test run on the CPU either way. This is a rough comparison on different seeds.

## Run

| | |
|---|---|
| Status | complete, 64 of 64 blocks |
| Code | `ddd6fa8be8c84dbeb1885e075ce0bac0878d9373` |
| Tests | All 42 passed, none skipped, including both CUDA checks |
| CPU and CUDA smoke comparison | 272,896 integers identical, reference digest matched |
| CPU replay after the run | Block 0 plus blocks 5, 37, 13 and 26, drawn at random, matched every digest and score. Block 0 also reproduced the saved model |
| Development check | `world_dev.py` reproduced both published pilot block digests |
| Timing block | 0.171 s, 749 worlds per second |
| Time | 15.5 s from the start of smoke, 46 s estimated for the full stage |
| Peak memory | 62 MiB CUDA reserved, 1,029 MiB host |

No other study was running. The run used a separate checkout with its own lock file. The replay ran on the same machine, so a replay elsewhere is still worthwhile.

## Limits

- The simulated rules fit the model's assumptions, except in test 9. Accuracy on worlds with unknown structure could be much lower.
- The state is four lamps, four switches and four buttons, fully visible. Nothing here covers images, text or hidden state.
- The nearest-example and random-route baselines are simple. No other trained model was compared.
- Only the four gains in the first table were required tests. The rest are exploratory.
