# 061 · Transfer a rule to a new load and friction

**Yes. Every planned check passed.** Experience with other pendulums replaced most of the practice on a new kind. With a rule learned from three earlier families, 2 practice pendulums did as well as 17 without it. Outside the training range, both settled 82.29% of first swings.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it work with 2 practice pendulums? | Outside the training range, at least 60% settled | 79 of 96 (82.29%) | Met |
| Is it better than using the same 2 without experience? | Outside the training range, carry over fresh | +72.92 ± 5.02 | Supported |
|  | Outside the training range, carry over nearest | +78.12 ± 4.49 | Supported |
| Is it close to 17? | Settled outside the range, no more than 10 points below | +0.00 ± 1.52, bound −3.04 | Met |
|  | Equation within 10%, at least 90% | 128 of 128 (100%) | Met |
|  | Overspeed on all pendulums, less than 5 points above | −1.56 ± 1.07, bound +0.57 | Met |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Every outcome](evidence.json) · [Request](../../requests/061-transfer-families.md) · [Design](../../binary/CARRY-TRANSFER.md)

## What to notice

- **Even one practice pendulum went a long way.** With experience, a single one gave 75.00% outside the range. Two without experience gave 9.38%.
- **Some practice is still needed.** With experience and none on the new family, 27.08% settled. Weight and friction change the sizes of the numbers, though not how they change with length.
- **Experience mattered less with more practice.** With 4 practice pendulums, learning fresh reached 55.21% against 83.33%. It still struggled when one rod was longer and the other shorter, 15.62% against 96.88%.
- **It was safer too.** Carry with 2 went too fast in 2 of 128 swings, and fresh with 2 in 50.
- **Two longer rods remain hard**, 56.25% settled. The true equation managed 62.50%.

## The test

In 060 each family of pendulums needed 17 for practice. A family shares one hidden tip weight and friction, and only the rod lengths vary.

Here the learner first studies three families, 17 pendulums each. It keeps what they have in common: how each number in the equation changes with rod length. Then it meets a fourth family with a different weight and friction. It practices on a few pendulums, which set the sizes of the numbers, and makes one attempt at each of 8 new ones. It is told their lengths and nothing else.

| Method | What it uses |
|---|---|
| Carry | The rule from three earlier families, plus 0, 1, 2 or 4 practice pendulums |
| Fresh | Only the 2, 4 or 17 practice pendulums |
| Nearest | The equation of the practice pendulum with the closest lengths |
| Old equation | One from an earlier family, unchanged |
| True equation | The simulator itself |

The number after each name is how many practice pendulums it used. Six of the 8 new pendulums in each family are outside the training range.

## Scores

| | All: settled | Outside the training range | Similar rods | Both longer | Both shorter | One longer, one shorter | Equation within 10% | Overspeed | Plan consistent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry, 0 | 31.25% | 27.08% | 43.75% | 21.88% | 31.25% | 28.12% | 16.41% | 25.78% | 85.94% |
| Carry, 1 | 81.25% | 75.00% | 100% | 68.75% | 90.62% | 65.62% | 99.22% | 4.69% | 84.38% |
| Carry, 2 | 85.94% | 82.29% | 96.88% | 56.25% | 90.62% | 100% | 100% | 1.56% | 84.38% |
| Carry, 4 | 86.72% | 83.33% | 96.88% | 62.50% | 90.62% | 96.88% | 100% | 2.34% | 85.16% |
| Fresh, 2 | 25.78% | 9.38% | 75.00% | 6.25% | 0% | 21.88% | 35.94% | 39.06% | 89.06% |
| Fresh, 4 | 65.62% | 55.21% | 96.88% | 62.50% | 87.50% | 15.62% | 96.88% | 14.06% | 82.03% |
| Fresh, 17 | 86.72% | 82.29% | 100% | 59.38% | 90.62% | 96.88% | 100% | 3.12% | 84.38% |
| Nearest, 1 | 17.19% | 2.08% | 62.50% | 6.25% | 0% | 0% | 19.53% | 46.09% | 100% |
| Nearest, 2 | 18.75% | 4.17% | 62.50% | 6.25% | 0% | 6.25% | 19.53% | 41.41% | 100% |
| Nearest, 4 | 19.53% | 5.21% | 62.50% | 6.25% | 0% | 9.38% | 30.47% | 39.84% | 94.53% |
| Old equation | 3.91% | 1.04% | 12.50% | 3.12% | 0% | 0% | 0.78% | 54.69% | 81.25% |
| True equation | 87.50% | 83.33% | 100% | 62.50% | 90.62% | 96.88% | 100% | 3.91% | 83.59% |

Overspeed while the training pendulums moved about: 1 of 1,088.


## All 104 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For overspeed, lower is better.

| | All: settled | Outside the training range | Similar rods | Both longer | Both shorter | One longer, one shorter | Equation within 10% | Overspeed | Plan consistent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry, 2 − Fresh, 2 | +60.16 ± 4.15 | +72.92 ± 5.02 | +21.88 ± 6.40 | +50.00 ± 11.18 | +90.62 ± 6.80 | +78.12 ± 10.17 | +64.06 ± 1.07 | −37.50 ± 6.75 | −4.69 ± 2.52 ~ |
| Carry, 2 − Nearest, 2 | +67.19 ± 3.59 | +78.12 ± 4.49 | +34.38 ± 7.53 | +50.00 ± 11.18 | +90.62 ± 6.80 | +93.75 ± 4.27 | +80.47 ± 1.60 | −39.84 ± 5.26 | −15.62 ± 4.49 ▼ |
| Carry, 2 − Carry, 0 | +54.69 ± 7.02 | +55.21 ± 7.09 | +53.12 ± 11.61 | +34.38 ± 11.83 | +59.38 ± 12.26 | +71.88 ± 11.15 | +83.59 ± 7.10 | −24.22 ± 7.17 | −1.56 ± 7.11 ~ |
| Carry, 2 − Carry, 1 | +4.69 ± 2.52 ~ | +7.29 ± 3.72 ~ | −3.12 ± 3.12 ~ | −12.50 ± 7.22 ~ | +0.00 ± 0.00 ~ | +34.38 ± 10.92 | +0.78 ± 0.78 ~ | −3.12 ± 1.40 | +0.00 ± 1.14 ~ |
| Carry, 2 − Nearest, 1 | +68.75 ± 3.42 | +80.21 ± 4.62 | +34.38 ± 7.53 | +50.00 ± 11.18 | +90.62 ± 6.80 | +100.00 ± 0.00 | +80.47 ± 1.60 | −44.53 ± 5.47 | −15.62 ± 4.49 ▼ |
| Carry, 2 − Carry, 4 | −0.78 ± 0.78 ~ | −1.04 ± 1.04 ~ | +0.00 ± 0.00 ~ | −6.25 ± 4.27 ~ | +0.00 ± 0.00 ~ | +3.12 ± 3.12 ~ | +0.00 ± 0.00 ~ | −0.78 ± 0.78 ~ | −0.78 ± 0.78 ~ |
| Carry, 2 − Fresh, 4 | +20.31 ± 2.52 | +27.08 ± 3.36 | +0.00 ± 0.00 ~ | −6.25 ± 11.06 ~ | +3.12 ± 3.12 ~ | +84.38 ± 5.98 | +3.12 ± 1.40 | −12.50 ± 2.55 | +2.34 ± 1.26 ~ |
| Carry, 2 − Nearest, 4 | +66.41 ± 2.73 | +77.08 ± 3.69 | +34.38 ± 7.53 | +50.00 ± 11.18 | +90.62 ± 6.80 | +90.62 ± 5.04 | +69.53 ± 3.22 | −38.28 ± 4.77 | −10.16 ± 3.27 ▼ |
| Carry, 2 − Fresh, 17 | −0.78 ± 1.38 ~ | +0.00 ± 1.52 ~ | −3.12 ± 3.12 ~ | −3.12 ± 3.12 ~ | +0.00 ± 0.00 ~ | +3.12 ± 3.12 ~ | +0.00 ± 0.00 ~ | −1.56 ± 1.07 ~ | +0.00 ± 1.14 ~ |
| Carry, 2 − Old equation | +82.03 ± 3.60 | +81.25 ± 4.27 | +84.38 ± 7.53 | +53.12 ± 11.61 | +90.62 ± 6.80 | +100.00 ± 0.00 | +99.22 ± 0.78 | −53.12 ± 7.53 | +3.12 ± 11.83 ~ |
| Carry, 2 − True equation | −1.56 ± 1.56 ~ | −1.04 ± 1.84 ~ | −3.12 ± 3.12 ~ | −6.25 ± 6.25 ~ | +0.00 ± 0.00 ~ | +3.12 ± 3.12 ~ | +0.00 ± 0.00 ~ | −2.34 ± 1.26 ~ | +0.78 ± 0.78 ~ |

**One and four pendulums, outside the training range**

| | Outside the range |
|---|---:|
| Carry, 1 − Nearest, 1 | +72.92 ± 6.78 |
| Carry, 1 − Fresh, 17 | −7.29 ± 4.29 ~ |

| | Outside the range |
|---|---:|
| Carry, 4 − Fresh, 4 | +28.12 ± 2.93 |
| Carry, 4 − Nearest, 4 | +78.12 ± 3.31 |
| Carry, 4 − Fresh, 17 | +1.04 ± 1.04 ~ |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 64 families, 1,088 training pendulums, 128 new ones, 1,536 first swings across 12 methods |
| Reviewed code | `426e32bea3aed0a771d28b2e1f2274bd0b0b49c2` |
| Tests | All 17 passed, none skipped, including CUDA. Run once and shared by studies 061–063 at this revision |
| CPU and CUDA smoke comparison | 1,033,360 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 116 scores were identical and the saved model was reproduced exactly. Block 8 is left for the separate reviewer |
| Evidence check | The audit confirmed every outcome in all 16 blocks against the saved results, without new trials |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 246.4 s from the start of smoke, 273 s estimated for the full stage |
| Compute, all blocks | 216.52 s wall, 216.62 s CPU |
| Simulation, fitting and scoring, CPU | 214.55 s |
| Ranking candidates, CUDA, including transfers | 1.83 s |
| Parity fixture | 0.14 s |
| Peak memory | 2 MiB CUDA reserved, 794 MiB host |

The replay used the same machine and libraries.

## Limits

- **The earlier experience was not free.** It took 51 pendulums in each block. The saving is only in practice on the new family.
- Weight and friction in the new family were drawn from the same ranges as before.
- The rod lengths were given exactly.
- The kind of rule, the planning method and the form of the equation were supplied.
- The margins of 10 and 5 points were chosen for this study.
- No correction was made for multiple comparisons.
