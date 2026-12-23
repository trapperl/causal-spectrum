# 013 · Diagnosing which part of the world changed

**Five of the six questions came out fully in favor. The sixth, whether active probes are worth using, was split.** Active probes gave better predictions and slightly better control than random or balanced probes. They did not give better diagnosis: the fixed balanced sequence named the changes correctly more often.

Gains are percentage points, ± one paired block standard error over 32 blocks. Supported means a gain above two standard errors, adverse means below minus two.

| Question | Required evidence | Result | Outcome |
|---|---|---:|---|
| 1. Does vision recover? | Camera localization, active over frozen | +99.85 ± 0.04 | Supported |
| | Appearance localization, active over fixed | +17.08 ± 0.48 | Supported |
| 2. Can motion tell the two 5-pixel shifts apart? | Whole camera, continuity over frozen | +99.84 ± 0.04 | Supported |
| | Scenery alone, continuity over frozen | +74.01 ± 0.42 | Supported |
| | Scenery alone, continuity over registration | +99.92 ± 0.03 | Supported |
| | At least 95% on each | 99.88% and 99.92% | Met |
| 3. Can it name simultaneous changes and preserve the rest? | Mixed cases exact, at least 90% | 97.78% | Met |
| | Each component detected, at least 90% | lowest 100% | Met |
| | Each component preserved, at least 90% | lowest 95.51% (motors) | Met |
| | Stable alarms, at most 5% | 0 of 64 | Met |
| 4. Are active probes worth using? | **Prediction:** forecast8 over random | +12.66 ± 0.53 | Supported |
| | forecast8 over balanced | +11.97 ± 0.55 | Supported |
| | **Diagnosis:** exact16 over random | +1.56 ± 0.66 | Supported |
| | exact16 over balanced | −1.27 ± 0.46 | **Adverse, so the claim fails** |
| | **Control:** goal over random | +0.52 ± 0.12 | Supported, small |
| | goal over balanced | +0.81 ± 0.13 | Supported, small |
| 5. Does selective revision help? | forecast8 over reset | +18.27 ± 0.44 | Supported |
| | precise8 over reset | +41.53 ± 0.34 | Supported |
| 6. Does it repair the 012 failure and reach goals? | reversal8 over the 012 rule | +85.33 ± 0.75 | Supported |
| | reversal8 over frozen | +84.81 ± 0.77 | Supported |
| | goal over the 012 rule | +64.36 ± 0.37 | Supported |
| | goal over frozen | +72.29 ± 0.39 | Supported |

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/013-diagnosis.md) · [Design](../../binary/DIAGNOSIS.md)

## Every adverse comparison

These are all of the 94 paired comparisons below minus two standard errors.

| Comparison | Difference |
|---|---:|
| Exact diagnosis after 8 probes, active against balanced | −2.20 ± 0.78 |
| Exact diagnosis after 16 probes, active against balanced | −1.27 ± 0.46 |
| Exact diagnosis after 16 probes, mixed cases only, active against balanced | −0.96 ± 0.47 |
| Whole camera moved 5 pixels, continuity against registration | −0.12 ± 0.03 |
| Whole camera moved 1 pixel, continuity against registration | −12.17 ± 0.26 |
| Scenery alone moved 1 pixel, continuity against the frozen decoder | −1.54 ± 0.36 |

## Seeing after a change

| Test | Repaired vision | Comparison |
|---|---:|---:|
| Camera moved, within half a pixel | 100% | 0.15% frozen |
| Appearance changed, within 0.05 pixel | 58.56% | 41.48% fixed decoder, same camera correction |
| Exact camera rotation and shift | 1,024 of 1,024 | – |

### Did the camera move, or only the scenery?

Each score is the share of 16,384 positions located within half a pixel.

| What moved | Continuity | Registration | Frozen | Continuity minus registration | Continuity minus frozen |
|---|---:|---:|---:|---:|---:|
| Whole camera, 5 pixels | 99.88% | 100% | 0.04% | −0.12 ± 0.03 | +99.84 ± 0.04 |
| Scenery alone, 5 pixels | 99.92% | 0% | 25.91% | +99.92 ± 0.03 | +74.01 ± 0.42 |
| Whole camera, 1 pixel | 87.83% | 100% | 1.07% | −12.17 ± 0.26 | +86.76 ± 0.27 |
| Scenery alone, 1 pixel | 88.11% | 0% | 89.65% | +88.11 ± 0.24 | −1.54 ± 0.36 |

Registration always assumes the camera moved, so it is perfect in one case and always wrong in the other. Continuity handles both, but **at one pixel it is wrong about 12% of the time.** This is a separate one-step test and does not feed the other results.

## Naming the change

Alarms: 1,972 of 1,984 changed worlds raised one within four presses (99.40%), 0 of 1,984 raised one early, and 0 of 64 unchanged worlds raised one.

| Component | Detected when changed | Left alone when unchanged |
|---|---:|---:|
| Camera | 100% | 100% |
| Appearance | 100% | 100% |
| Motors | 100% | 95.51% |
| Inertia | 100% | 99.32% |
| Current | 100% | 100% |

These use the active probes. It never missed a changed component. Its errors were false additions, mostly motors: 46 of 1,024 worlds with intact motors were flagged.

All five flags exactly right:

| Probes | After 4 | After 8 | After 16 | Mixed | Single change | Unchanged | Both motor axes |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Active** | 86.47% | 93.46% | 97.46% | 97.78% | 95.62% | 98.44% | 99.61% |
| Random | 80.42% | 92.82% | 95.90% | 96.03% | 94.38% | 100% | 98.34% |
| Balanced | 83.64% | 95.65% | 98.73% | 98.74% | 98.44% | 100% | 99.90% |

The last four columns are after 16 probes. Active led both alternatives after 4 probes, by +6.05 ± 0.89 and +2.83 ± 1.13. Balanced had overtaken it by 8.

## Predicting afterwards

The share of 16,384 forecasts within one pixel, from two frames and the commands.

| Model | 1 step | 8 steps | 16 steps | 8 steps, within 0.25 |
|---|---:|---:|---:|---:|
| **Active** | 100% | 86.80% | 74.98% | 55.98% |
| Random | 100% | 74.14% | 63.16% | 49.38% |
| Balanced | 100% | 74.84% | 63.90% | 51.06% |
| Reset, all motion parts revised | 100% | 68.53% | 40.31% | 14.45% |
| Frozen, no repair | 36.36% | 8.42% | 7.04% | 5.33% |
| 012 repair rule | 44.29% | 9.17% | 7.39% | 5.39% |

By type of change, 8 steps, within one pixel:

| Model | Only a one-pair reversal | Reversal plus other changes | Any reversal | Only motors changed | Current changed | Unchanged |
|---|---:|---:|---:|---:|---:|---:|
| **Active** | 100% | 86.67% | 87.50% | 100% | 73.69% | 100% |
| Random | 100% | 71.82% | 73.58% | 100% | 48.57% | 100% |
| Balanced | 100% | 72.50% | 74.22% | 100% | 49.79% | 100% |
| Reset, all motion parts revised | 74.61% | 68.83% | 69.19% | 73.44% | 64.53% | 82.03% |
| Frozen, no repair | 9.38% | 2.24% | 2.69% | 6.05% | 1.42% | 100% |
| 012 repair rule | 8.20% | 1.77% | 2.17% | 13.09% | 1.54% | 100% |

- **The active advantage is concentrated in worlds where the current changed,** +25.12 ± 1.01 over random and +23.90 ± 1.08 over balanced. With only motors changed, all three probe strategies scored 100%.
- The isolated reversal that 012 could not repair is fixed in every trial, but that is only 32 worlds and any of the three strategies does it. The second column is worked out from the first and third.
- Selective revision protects what was intact. Revising every motion part lowered unchanged worlds to 82.03%.

## Reaching a goal

| Controller | Last 8 steps within 1 pixel | Within half a pixel | Final step within 1 pixel | Mixed changes | Unchanged |
|---|---:|---:|---:|---:|---:|
| **Active** | 95.78% | 59.35% | 96.34% | 95.09% | 99.41% |
| Random | 95.26% | 57.12% | 95.80% | 94.51% | 99.41% |
| Balanced | 94.97% | 57.46% | 95.85% | 94.13% | 99.41% |
| Reset, all motion parts revised | 95.53% | 57.53% | 96.19% | 94.83% | 99.80% |
| Frozen, no repair | 23.49% | 11.55% | 23.54% | 13.91% | 99.41% |
| 012 repair rule | 31.42% | 15.58% | 31.49% | 22.13% | 99.41% |

Repair matters a great deal here, but **how it is done hardly does.** Replanning after every frame probably hides most of the model error. Active beat reset by only +0.25 ± 0.09, and its final-step leads over random, balanced and reset were all inconclusive. These scores do not charge for the 16 probes.

## Cost

| | |
|---|---|
| Learning to see, CPU | 11.24 s |
| Learning motion, CPU | 0.094 s |
| Monitoring and investigation, all three strategies, CPU | 9.47 s |
| Forecast and vision tests, CPU | 5.27 s |
| Goal planning, CUDA, including transfers | 4.33 s |
| Rest of the goal flights, CPU | 13.58 s |
| All blocks | 47.74 s wall, 47.74 s CPU |
| Training throughput | 181 worlds per second |
| Evaluation throughput, forecasts and goal flights | 88 worlds per second |
| Overall throughput | 42.9 worlds per second, 38.0 including smoke and pauses |
| Saved model | 21,858 bytes as compact JSON |

CUDA planning was 9% of the time. The rest ran on the CPU.

## Run

| | |
|---|---|
| Status | complete, 32 of 32 blocks, 2,048 worlds |
| Code | `3b2768d9089c5e29d03ab29811f375b4cd10430c` |
| Tests | All 25 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 3,860,000 planning costs identical, reference digest matched |
| CPU replay after the run | **All 32 blocks matched.** Every score was identical and the first model retrained exactly, with no use of the allowed tolerances |
| Timing block | 1.47 s, 43.6 worlds per second |
| Time | 53.9 s from the start of smoke, 73 s estimated for the full stage |
| Peak memory | 48 MiB CUDA reserved, 868 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- **The learner is given the list of possible changes.** Its motion groups match the ones the simulator alters, so this is choosing among known explanations and not discovering new physics.
- **The probe window is scheduled.** The alarm does not start it, so this does not test deciding when to investigate.
- Small groups: 64 worlds had no change and 32 had only an isolated reversal.
- Images are synthetic, with one bright object and a background that is easy to align.
- No correction was made for multiple comparisons.
