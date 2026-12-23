# 057 · Swing up without a demonstration

**Yes, and by a wide margin. Every planned check passed.** The computer learned its own equation of motion, planned its own swing-up from it, and settled 95.70% of trials. It was never shown a successful swing.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it work? | At least 50% settled | 245 of 256 (95.70%) | Met |
| Is it better than the controls? | Settled, learned over swapped | +66.41 ± 5.50 | Supported |
|  | Settled, learned over open launch | +91.80 ± 1.68 | Supported |
|  | Settled, learned over no hold | +95.70 ± 1.48 | Supported |
|  | Settled, learned over no torque | +95.70 ± 1.48 | Supported |
| Does it recover from a push? | Settled after a push, learned over swapped | +62.50 ± 5.93 | Supported |
|  | Settled after a push, learned over open launch | +91.41 ± 2.96 | Supported |
| Are noisier experiments worse? (reported) | Settled, learned over 20× noise | +0.78 ± 0.78 | Inconclusive |
| How far is it from the true equation? (reported) | Settled, learned over true equation | −0.39 ± 0.39 | Inconclusive |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/057-swing-without-demo.md) · [Design](../../binary/FREE-PLAN.md)

## What to notice

- **It matched the true equation as far as this test can tell.** The same planner given perfect physics settled 246 of 256 trials, against 245.
- **Every pendulum succeeded at least once.** 61 of 64 settled in at least three of their four trials.
- **All 11 failures followed a push.** Without one, all 128 trials settled. With one, 91.41% did.
- **Very accurate sensors were not needed for this.** Learning from data with 20 times the noise settled 94.92%, and the difference was inconclusive.
- **The equation has to fit the pendulum.** Using one learned from a different pendulum settled 29.30%.
- **Feedback was essential.** Replaying the planned torques during the swing settled only 3.91%.

## The test

Each pendulum starts hanging straight down and at rest, with one motor at the shoulder. Beforehand, the learner runs 2,304 separate one-step experiments on it, 46 seconds of motion in total, and finds an equation as in 056. A planner then uses that equation to work out a whole swing-up and a set of feedback rules. It has only the start, the goal and the motor limits, and a rough first guess that need not obey the physics.

Execution lasts 3.2 seconds for the swing and 2 seconds for the hold, with no reset between. Half the trials get a surprise push at both joints halfway up. Each pendulum has four trials, all using one plan made in advance. There are 64 pendulums and 256 trials.

Swapped uses another pendulum's equation and plan. Open launch replays the planned torques, then uses feedback to balance. No hold turns the motor off after arrival.

## Scores

| | Learned | Learned, 20× noise | Swapped | True equation | Open launch | No hold | No torque |
|---|---:|---:|---:|---:|---:|---:|---:|
| Upright at handoff | 95.70% | 94.92% | 32.03% | 96.09% | 15.62% | 95.70% | 0% |
| Held for 0.4 s | 95.70% | 94.92% | 30.08% | 96.09% | 3.91% | 53.91% | 0% |
| Held for 2 s | 95.70% | 94.92% | 30.08% | 96.09% | 3.91% | 0% | 0% |
| All: settled | 95.70% | 94.92% | 29.30% | 96.09% | 3.91% | 0% | 0% |
| Not pushed: settled | 100% | 99.22% | 29.69% | 100% | 7.81% | 0% | 0% |
| Pushed: settled | 91.41% | 90.62% | 28.91% | 92.19% | 0% | 0% | 0% |
| Overspeed | 0.78% | 1.17% | 22.27% | 0.78% | 1.56% | 0.78% | 0% |
| Pendulums settled at least once in 4 | 100% | 100% | 34.38% | 100% | 7.81% | 0% | 0% |
| Pendulums settled at least 3 times in 4 | 95.31% | 96.88% | 28.12% | 95.31% | 0% | 0% | 0% |
| Plan consistent with its own equation | 93.75% | 95.31% | 93.75% | 93.75% |  |  |  |
| Equation within 10% | 100% | 100% | 9.38% | 100% |  |  |  |
| Equation within 10%, high speed | 100% | 100% | 17.19% | 100% |  |  |  |


## All 63 paired comparisons

Percentage points, ± one standard error. ▼ marks a result significantly worse for the first-named method, ~ marks inconclusive. For overspeed, lower is better.

| | Learned − Learned, 20× noise | Learned − Swapped | Learned − True equation | Learned − Open launch | Learned − No hold | Learned − No torque |
|---|---:|---:|---:|---:|---:|---:|
| Upright at handoff | +0.78 ± 0.78 ~ | +63.67 ± 5.48 | −0.39 ± 0.39 ~ | +80.08 ± 1.99 | +0.00 ± 0.00 ~ | +95.70 ± 1.48 |
| Held for 0.4 s | +0.78 ± 0.78 ~ | +65.62 ± 5.41 | −0.39 ± 0.39 ~ | +91.80 ± 1.68 | +41.80 ± 4.14 | +95.70 ± 1.48 |
| Held for 2 s | +0.78 ± 0.78 ~ | +65.62 ± 5.41 | −0.39 ± 0.39 ~ | +91.80 ± 1.68 | +95.70 ± 1.48 | +95.70 ± 1.48 |
| All: settled | +0.78 ± 0.78 ~ | +66.41 ± 5.50 | −0.39 ± 0.39 ~ | +91.80 ± 1.68 | +95.70 ± 1.48 | +95.70 ± 1.48 |
| Not pushed: settled | +0.78 ± 0.78 ~ | +70.31 ± 5.80 | +0.00 ± 0.00 ~ | +92.19 ± 2.99 | +100.00 ± 0.00 | +100.00 ± 0.00 |
| Pushed: settled | +0.78 ± 1.38 ~ | +62.50 ± 5.93 | −0.78 ± 0.78 ~ | +91.41 ± 2.96 | +91.41 ± 2.96 | +91.41 ± 2.96 |
| Overspeed | −0.39 ± 0.39 ~ | −21.48 ± 4.49 | +0.00 ± 0.00 ~ | −0.78 ± 0.53 ~ | +0.00 ± 0.00 ~ | +0.78 ± 0.78 ~ |
| Pendulums settled at least once in 4 | +0.00 ± 0.00 ~ | +65.62 ± 5.98 | +0.00 ± 0.00 ~ | +92.19 ± 2.99 | +100.00 ± 0.00 | +100.00 ± 0.00 |
| Pendulums settled at least 3 times in 4 | −1.56 ± 1.56 ~ | +67.19 ± 5.92 | +0.00 ± 0.00 ~ | +95.31 ± 2.52 | +95.31 ± 2.52 | +95.31 ± 2.52 |
| Plan consistent with its own equation | −1.56 ± 2.77 ~ | +0.00 ± 0.00 ~ | +0.00 ± 2.28 ~ |  |  |  |
| Equation within 10% | +0.00 ± 0.00 ~ | +90.62 ± 3.87 | +0.00 ± 0.00 ~ |  |  |  |
| Equation within 10%, high speed | +0.00 ± 0.00 ~ | +82.81 ± 5.92 | +0.00 ± 0.00 ~ |  |  |  |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 256 tasks |
| Reviewed code | `7ed01f4d68e6256d460dbd976a3af827c3f3e265` |
| Tests | All 27 passed, none skipped, including CUDA. Run once and shared by studies 054–058 at this revision |
| CPU and CUDA smoke comparison | 757,840 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 75 scores were identical and the saved model was reproduced exactly. Block 10 is left for the separate reviewer |
| Time | 44.0 s from the start of smoke, 51 s estimated for the full stage |
| Compute, all blocks | 35.84 s wall, 35.85 s CPU |
| Simulation, fitting and scoring, CPU | 34.27 s |
| Ranking candidates, CUDA, including transfers | 1.44 s |
| Shared parity fixture | 0.13 s |
| Peak memory | 2 MiB CUDA reserved, 789 MiB host |

The replay used the same machine and libraries.

## Limits

- People supplied the planning and feedback methods, the start and goal, and the form the equation could take. The computer did not invent these.
- The one-step experiments could start from any position and speed, including near upright, which a real machine may not allow.
- The score should not be compared directly with 46.19% in 050. The time allowed, the learning data, the planner and the pendulums all differ.
- This is a simulation with exact timing and an ideal motor.
- No correction was made for multiple comparisons.
