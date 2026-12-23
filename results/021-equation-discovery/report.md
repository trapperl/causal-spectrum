# 021 · Can a model work out hidden forces from pixels and commands?

**Everything passed.** From video and commands alone, the learner found the exact hidden terms in all but one of the worlds it could describe, and added nothing where there was nothing to find. When the true force was outside its vocabulary, a fitted curve gave a much better approximation.

| Evidence fixed before the run | Result | Outcome |
|---|---:|---|
| Exact added terms found, at least 80% | 383 of 384 (99.74%) | Met |
| Terms wrongly added when there were none, at most 5% | 0 of 64 | Met |
| Representable worlds, 8-step forecasts, symbolic over old | +60.27 ± 0.63 | Supported |
| Representable worlds, 8-step forecasts, symbolic over dense | +75.08 ± 0.54 | Supported |
| **Separate claim:** saturated worlds, rational over symbolic | +22.66 ± 1.64 | Supported |

Gains are percentage points, ± one paired block standard error over 16 blocks. Supported means above two standard errors, adverse means below minus two.

This is simulated physics. Each learner sees 257 noisy frames and 256 random commands, then chooses up to three added terms from 536 candidates. It can also bend one term with a fitted rational curve. Of the 512 worlds, 384 have forces it can represent, 64 have a saturated force it cannot represent exactly and 64 have no added force.

[Summary](summary.json) · [Smoke](smoke.json) · [Saved model](model.json) · [Request](../../requests/021-equation-discovery.md) · [Design](../../binary/INQUIRY.md)

## Finding the terms

| | Worlds | Share |
|---|---:|---:|
| Exact terms found | 383 of 384 | 99.74% |
| Exact terms, every number within 0.05 | 383 of 384 | 99.74% |
| Nothing added when there was nothing | 64 of 64 | 100% |
| Curve used on saturated worlds | 63 of 64 | 98.44% |
| Curve used where not needed | 1 of 448 | 0.22% |

## Forecasts

Each world has 16 fresh starts, forecast from two frames and the commands.

| | 1 step, within 0.1 | 4 steps, within 1 | 8 steps, within 1 | 8 steps, within 0.25 |
|---|---:|---:|---:|---:|
| Symbolic: chosen terms | 92.22% | 98.49% | 96.58% | 86.05% |
| Old: original nine terms | 51.88% | 62.46% | 44.20% | 20.25% |
| Rational: symbolic plus a fitted curve | 98.39% | 99.58% | 99.41% | 93.54% |
| Dense: every candidate term | 34.19% | 58.28% | 24.18% | 2.22% |

| | Representable worlds, 8 steps | Saturated worlds, 8 steps | No added force, 8 steps |
|---|---:|---:|---:|
| Symbolic: chosen terms | 99.89% | 73.34% | 100% |
| Old: original nine terms | 39.62% | 15.92% | 100% |
| Rational: symbolic plus a fitted curve | 99.89% | 96.00% | 100% |
| Dense: every candidate term | 24.80% | 12.79% | 31.84% |

**The dense comparison is weak evidence.** Dense did worse than the old model overall, including 31.84% on worlds with no added force, where the old model scored 100%. It uses one fixed penalty, so a better-tuned version might do much better.

## Flying to a goal

| | Goal flight, within 1 | Goal flight, within 0.5 |
|---|---:|---:|
| Symbolic: chosen terms | 97.83% | 58.72% |
| Old: original nine terms | 88.70% | 47.83% |

Scores are the last 8 of 32 commands. These flights did not use the rational curve.

## The saved example

The saved model is world zero of block zero, chosen in advance. **It selected no added terms and no curve,** so it only shows the original nine terms:

| Term | Effect on x | Effect on y |
|---|---:|---:|
| Constant drift | +0.0191 | −0.0291 |
| Velocity x | +0.6164 | −0.0374 |
| Velocity y | +0.0386 | +0.6169 |
| Command x | −0.7790 | −0.6541 |
| Command y | +0.6505 | −0.7758 |
| sin X | +0.0014 | −0.0004 |
| cos X | −0.0001 | +0.0003 |
| sin Y | +0.0007 | −0.0004 |
| cos Y | +0.0002 | −0.0003 |

X and Y are pixel position × π/16. A different saved world would be needed to show a discovered equation.

## All 37 paired comparisons

▼ marks a result significantly worse for the first-named method, ~ marks inconclusive, and the rest are supported gains.

| | symbolic − old | symbolic − dense | symbolic − rational | rational − old | rational − dense |
|---|---:|---:|---:|---:|---:|
| 1 step, within 0.1 | +40.34 ± 0.68 | +58.03 ± 0.36 | −6.16 ± 0.32 ▼ | +46.51 ± 0.65 | +64.20 ± 0.42 |
| 4 steps, within 1 | +36.02 ± 0.52 | +40.21 ± 0.45 | −1.10 ± 0.16 ▼ | +37.12 ± 0.53 | +41.31 ± 0.47 |
| 8 steps, within 1 | +52.38 ± 0.55 | +72.40 ± 0.57 | −2.83 ± 0.21 ▼ | +55.21 ± 0.61 | +75.23 ± 0.62 |
| 8 steps, within 0.25 | +65.80 ± 0.36 | +83.83 ± 0.31 | −7.50 ± 0.23 ▼ | +73.29 ± 0.31 | +91.32 ± 0.32 |
| Representable worlds, 8 steps | +60.27 ± 0.63 | +75.08 ± 0.54 | +0.00 ± 0.00 ~ | +60.27 ± 0.63 | +75.08 ± 0.54 |
| Saturated worlds, 8 steps | +57.42 ± 2.55 | +60.55 ± 1.70 | −22.66 ± 1.64 ▼ | +80.08 ± 2.88 | +83.20 ± 2.23 |
| No added force, 8 steps | +0.00 ± 0.00 ~ | +68.16 ± 1.77 | +0.00 ± 0.00 ~ | +0.00 ± 0.00 ~ | +68.16 ± 1.77 |
| Goal flight, within 1 | +9.13 ± 0.77 | – | – | – | – |
| Goal flight, within 0.5 | +10.89 ± 1.16 | – | – | – | – |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 512 worlds |
| Reviewed code | `cfdc1c9900b079d2ef85d2c49812e56d1571fc74` |
| Tests | All 41 passed, none skipped, including CUDA. One test run was shared by 019–023, as requested |
| CPU and CUDA smoke comparison | 325,000 planning costs identical, reference digest matched |
| CPU replay after the run | **All 16 blocks matched.** Every score was identical and the saved model was reproduced exactly, with no use of the allowed tolerances |
| Timing block | 0.70 s, 45.8 worlds per second |
| Time | 16.1 s from the start of smoke, 22 s estimated for the full stage |
| Discovery, term search and curve fitting, CPU | 6.32 s |
| Planning, CUDA, including transfers | 2.17 s, 18% of the time |
| Simulation, vision and scoring, CPU | 3.15 s |
| All blocks | 11.78 s wall, 11.77 s CPU, 43.5 worlds per second |
| Peak memory | 6 MiB CUDA reserved, 846 MiB host |

The replay ran on the same machine and libraries, so a replay elsewhere is still worthwhile.

## Limits

- **People supplied the building blocks.** The true terms were in the candidate list for the representable worlds. This recovers hidden simulated physics and is not a new mathematical or scientific result.
- Everything is simulated, with simple images.
- No correction was made for multiple comparisons.
