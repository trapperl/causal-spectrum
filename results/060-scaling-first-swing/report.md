# 060 · Discover the length scaling rule and swing on a new body on the first try

**Yes. Every planned check passed.** After watching 17 pendulums with different rod lengths, the learner worked out how its equation changes with length. It then swung up new pendulums on the very first try in 83.59% of cases, given only their two lengths. That matches a planner given the true physics.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it find the rule? | Both exponents within 0.10, at least 13 of 16 families | 16 of 16 (100%) | Met |
|  | Families with the right exponents, learned over shuffled | +100.00 ± 0.00 | Supported |
| Does it predict the motor's effect? | Within 2% at every elbow angle tested, at least 90% | 128 of 128 (100%) | Met |
| Does the first swing work? | All new pendulums, at least 70% settled | 107 of 128 (83.59%) | Met |
|  | Outside the training range, at least 60% settled | 76 of 96 (79.17%) | Met |
| Is it better than simpler ways to transfer? | Outside the training range, learned over nearest | +66.67 ± 4.56 | Supported |
|  | Outside the training range, learned over straight line | +58.33 ± 4.03 | Supported |
|  | Outside the training range, learned over shuffled | +78.12 ± 5.64 | Supported |
| Does this one number matter? | Outside the training range, learned over one number frozen | +79.17 ± 5.79 | Supported |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Evidence from every family](evidence.json) · [Request](../../requests/060-scaling-first-swing.md) · [Design](../../binary/SCALING.md)

## What to notice

- **All 16 families found the same rule.** The motor's direct effect on the shoulder falls with the square of the upper rod's length, and does not depend on the lower rod. The estimated exponents averaged −2.0000 and 0.0000, with spreads of 0.0001 and 0.0001. The learner was not told these values.
- **It was as good as knowing the physics.** Both settled 107 of 128, though not always the same ones. 2 settled only with the learned rule and 2 only with the true equation.
- **The rule mattered most outside the training range.** For rods like those already seen, reusing the nearest pendulum's equation did about as well, 93.75% against 96.88%. Outside that range it managed 12.50% against 79.17%.
- **Getting this one number wrong ruined the swing.** With it frozen at its standard value and the rest unchanged, none of the 96 pendulums outside the range settled.
- **Longer rods were the weak spot.** Only 56.25% settled when both rods were longer. The true equation did no better, 50.00%, which points to the planner or the motor rather than the learned rule.

## The test

There are 16 families. Within a family, the hidden tip weight and friction stay the same and only the rod lengths vary.

1. **Watch.** Each of 17 pendulums starts hanging and moves about for 48 seconds. The learner fits an equation to each one.
2. **Find the rule.** It compares the 17 equations and works out how each number in them changes with the two lengths.
3. **Swing.** For 8 new pendulums, it is told only the lengths. It predicts the equation, plans a swing and makes one attempt, with no practice.

Two of the 8 new pendulums have rods within 10% of standard. The other 6 are outside the training range, with rods 23 to 35% longer or shorter.

| Method | Where its equation comes from |
|---|---|
| Learned rule | The rule found in step 2 |
| One number frozen | The same, but the motor's direct effect on the shoulder keeps its standard value |
| Nearest | The training pendulum with the closest lengths |
| Straight line | The same numbers, assumed to change along a straight line with length |
| Shuffled | The rule found after mixing up which lengths belong to which pendulum |
| Standard | The pendulum with standard rods |
| True equation | The simulator itself |

All methods use the same planner, sensors and starting position.

## Scores

| | Learned rule | One number frozen | Nearest | Straight line | Shuffled | Standard | True equation |
|---|---:|---:|---:|---:|---:|---:|---:|
| All: settled | 83.59% | 1.56% | 32.81% | 39.06% | 12.50% | 10.94% | 83.59% |
| Outside the training range: settled | 79.17% | 0% | 12.50% | 20.83% | 1.04% | 0% | 79.17% |
| Similar rods: settled | 96.88% | 6.25% | 93.75% | 93.75% | 46.88% | 43.75% | 96.88% |
| Both longer: settled | 56.25% | 0% | 9.38% | 12.50% | 3.12% | 0% | 50.00% |
| Both shorter: settled | 93.75% | 0% | 3.12% | 50.00% | 0% | 0% | 93.75% |
| One longer, one shorter: settled | 87.50% | 0% | 25.00% | 0% | 0% | 0% | 93.75% |
| Upright at handoff | 85.94% | 3.12% | 33.59% | 41.41% | 12.50% | 13.28% | 85.94% |
| Held for 2 s | 85.94% | 1.56% | 32.81% | 39.06% | 12.50% | 10.94% | 85.94% |
| Overspeed | 8.59% | 28.12% | 38.28% | 28.12% | 43.75% | 45.31% | 7.81% |
| Plan consistent with its equation | 82.03% | 78.91% | 89.84% | 58.59% | 78.91% | 93.75% | 84.38% |
| Effect of the motor within 2% | 100% | 1.56% | 3.91% | 7.81% | 3.91% | 1.56% | 100% |
| Equation within 10% | 100% | 25.00% | 35.16% | 40.62% | 17.19% | 16.41% | 100% |

**The rule, measured by family**

| | Learned | Shuffled |
|---|---:|---:|
| Families with the expected exponents | 16 of 16 | 0 of 16 |

Overspeed while the training pendulums moved about: 0 of 272.


## What each family found

The two exponents say how the motor's direct effect on the shoulder changes with each rod's length. The values expected before the run were −2 and 0.

| Family | Upper rod | Lower rod | Upper, shuffled | Lower, shuffled | Largest motor error | Settled of 8 | True equation, of 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | −1.9999 | 0.0003 | −0.8942 | −1.1846 | 0.015% | 4 | 4 |
| 1 | −2.0000 | 0.0002 | 0.0195 | −0.2456 | 0.008% | 8 | 8 |
| 2 | −2.0000 | −0.0001 | 1.3702 | 1.6112 | 0.005% | 6 | 6 |
| 3 | −1.9998 | −0.0002 | −0.3991 | 1.0250 | 0.014% | 8 | 8 |
| 4 | −2.0000 | 0.0001 | −0.1732 | 0.0454 | 0.005% | 8 | 8 |
| 5 | −2.0000 | 0.0000 | 0.6695 | −0.0831 | 0.003% | 6 | 6 |
| 6 | −1.9999 | 0.0000 | −1.2512 | 0.3036 | 0.004% | 8 | 8 |
| 7 | −2.0002 | −0.0003 | 0.4851 | −0.5013 | 0.021% | 6 | 6 |
| 8 | −2.0000 | −0.0001 | −0.5116 | −0.4230 | 0.004% | 8 | 8 |
| 9 | −2.0000 | 0.0000 | 0.2616 | 0.0378 | 0.002% | 8 | 8 |
| 10 | −1.9999 | 0.0000 | −0.0063 | 0.0754 | 0.003% | 4 | 6 |
| 11 | −2.0002 | 0.0001 | 1.6356 | −1.1022 | 0.013% | 5 | 5 |
| 12 | −1.9998 | −0.0001 | −0.4286 | −0.4434 | 0.009% | 6 | 6 |
| 13 | −1.9998 | −0.0001 | −0.1806 | −0.2717 | 0.009% | 8 | 6 |
| 14 | −2.0002 | 0.0000 | 0.4155 | 0.2954 | 0.010% | 6 | 6 |
| 15 | −1.9999 | 0.0002 | 0.8839 | 0.5174 | 0.009% | 8 | 8 |

## All 73 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For overspeed, lower is better.

| | Learned rule − Shuffled | Learned rule − One number frozen | Learned rule − Nearest | Learned rule − Straight line | Learned rule − Standard | Learned rule − True equation |
|---|---:|---:|---:|---:|---:|---:|
| All: settled | +71.09 ± 3.91 | +82.03 ± 4.41 | +50.78 ± 4.03 | +44.53 ± 3.01 | +72.66 ± 3.07 | +0.00 ± 2.28 ~ |
| Outside the training range: settled | +78.12 ± 5.64 | +79.17 ± 5.79 | +66.67 ± 4.56 | +58.33 ± 4.03 | +79.17 ± 5.79 | +0.00 ± 3.04 ~ |
| Similar rods: settled | +50.00 ± 9.13 | +90.62 ± 5.04 | +3.12 ± 5.53 ~ | +3.12 ± 3.12 ~ | +53.12 ± 9.65 | +0.00 ± 0.00 ~ |
| Both longer: settled | +53.12 ± 12.47 | +56.25 ± 12.81 | +46.88 ± 11.61 | +43.75 ± 11.97 | +56.25 ± 12.81 | +6.25 ± 6.25 ~ |
| Both shorter: settled | +93.75 ± 6.25 | +93.75 ± 6.25 | +90.62 ± 6.80 | +43.75 ± 11.06 | +93.75 ± 6.25 | +0.00 ± 0.00 ~ |
| One longer, one shorter: settled | +87.50 ± 7.22 | +87.50 ± 7.22 | +62.50 ± 7.22 | +87.50 ± 7.22 | +87.50 ± 7.22 | −6.25 ± 6.25 ~ |
| Upright at handoff | +73.44 ± 4.25 | +82.81 ± 4.25 | +52.34 ± 3.99 | +44.53 ± 3.60 | +72.66 ± 3.99 | +0.00 ± 2.28 ~ |
| Held for 2 s | +73.44 ± 4.25 | +84.38 ± 4.35 | +53.12 ± 4.19 | +46.88 ± 4.03 | +75.00 ± 3.42 | +0.00 ± 2.28 ~ |
| Overspeed | −35.16 ± 6.87 | −19.53 ± 4.41 | −29.69 ± 4.69 | −19.53 ± 4.56 | −36.72 ± 7.08 | +0.78 ± 0.78 ~ |
| Plan consistent with its equation | +3.12 ± 6.09 ~ | +3.12 ± 6.51 ~ | −7.81 ± 3.20 ▼ | +23.44 ± 3.40 | −11.72 ± 6.19 ~ | −2.34 ± 1.70 ~ |
| Effect of the motor within 2% | +96.09 ± 1.88 | +98.44 ± 1.07 | +96.09 ± 1.50 | +92.19 ± 1.93 | +98.44 ± 1.07 | +0.00 ± 0.00 ~ |
| Equation within 10% | +82.81 ± 1.93 | +75.00 ± 0.00 | +64.84 ± 2.61 | +59.38 ± 3.12 | +83.59 ± 1.88 | +0.00 ± 0.00 ~ |
| Families with the expected exponents | +100.00 ± 0.00 |  |  |  |  |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 16 families, 272 training pendulums and 128 new ones, 896 first swings across 7 methods |
| Reviewed code | `8cce4becbf9d66782d42a9334e95b232f60adda1` |
| Tests | All 11 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 606,960 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 87 scores were identical and the saved model was reproduced exactly. Block 1 is left for the separate reviewer |
| Evidence check | The audit confirmed all 16 family records against the saved results, without new swings |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, device NVIDIA GeForce RTX 4090 |
| Time | 168.6 s from the start of smoke, 168 s estimated for the full stage |
| Compute, all blocks | 147.29 s wall, 147.18 s CPU |
| Simulation, fitting and scoring, CPU | 145.32 s |
| Ranking candidates, CUDA, including transfers | 1.82 s |
| Parity fixture | 0.15 s |
| Peak memory | 2 MiB CUDA reserved, 797 MiB host |

The replay used the same machine and libraries.

## Limits

- **People supplied the kind of rule to look for.** The learner assumed each number follows a power of the lengths, or a sum of two. It chose the terms, exponents and sizes itself.
- People had already noticed this pattern in 059, and chose the values to test before this run.
- The rule holds within one family. Each family learned from its own 17 pendulums. Carrying a rule to a different weight or friction was not tested.
- The lengths were given exactly, and the learning sensors were 20 times more accurate than those used for balancing.
- Freezing one number shows that this planner needs it. It does not show that no other approach could work.
- The planning method, the goal and the form of the equation were supplied, and everything is simulated.
- No correction was made for multiple comparisons.
