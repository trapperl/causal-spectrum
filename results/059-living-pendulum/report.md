# 059 · One pendulum, one start, four attempts

**Yes. Every planned check passed.** Starting from rest and never reset, the pendulum learned its own equation from its own motion and settled 93.75% of second attempts. When its rods secretly changed length, it noticed every time, learned again and settled 90.62% of the changed pendulums.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| Does it learn to swing up? | Attempt 2, at least 70% settled | 60 of 64 (93.75%) | Met |
|  | Attempt 2, revised plan over first plan | +26.56 ± 4.25 | Supported |
| Does it notice the change? | At least 80% detected | 32 of 32 (100%) | Met |
| Are false alarms rare? | At most 10% on attempt 3 | 0 of 32 (0%) | Met |
| Does it recover? | Changed rods, attempt 4, at least 50% settled | 29 of 32 (90.62%) | Met |
|  | Changed rods, alarm over keeping the old plan | +87.50 ± 5.59 | Supported |
|  | All pendulums, alarm over keeping the old plan | +43.75 ± 2.80 | Supported |
| Is waiting for an alarm better than always using the new plan? (separate test) | All pendulums, alarm over always | +0.00 ± 0.00 | Inconclusive |

Differences are percentage points, ± one paired standard error over 16 blocks. Supported means better by more than two standard errors, adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Example model](model.json) · [Request](../../requests/059-living-pendulum.md) · [Design](../../binary/LIVING.md)

## What to notice

- **Ten seconds of motion were already useful.** After 512 steps, 41 of 64 pendulums settled on their first try.
- **More experience made it better.** The revised equation was accurate for all 64 pendulums, up from 29. From the same starting moment, the revised plan settled 60 and the first plan 43.
- **The change usually ruined the swing under way.** Only 5 of 32 changed pendulums settled during it. Unchanged ones settled 30 of 32.
- **The old plan was then nearly useless.** It settled 1 of 32 changed pendulums on attempt 4, against 29 with the new one.
- **23 of 32 completed the whole story**: they settled, failed when the rods changed, and settled again.
- **The alarm was perfect but made no difference here.** It caught all 32 changes within 0.24 seconds with no false alarms. Always switching to the new plan scored the same. On changed pendulums the two made the same choice, and on unchanged ones the old and new plans did equally well.
- **Longer rods were harder**, 13 of 16 against 16 of 16 for shorter ones.
- **Some swings went too fast.** 14 of 64 pendulums broke the speed limit in at least one attempt. 10 did so on attempt 3. None did while exploring or braking.

## The test

Each of 64 pendulums runs for 167.04 simulated seconds without a break. It is placed at rest once, at the start. Everything after that comes from its own motor, including getting back down after a fall.

| Attempt | What happens first |
|---|---|
| 1 | Moves about for 512 steps, fits its first equation and plans a swing |
| 2 | Moves about for 1,600 more, then fits again using everything so far |
| 3 | Repeats the plan from attempt 2. On half the pendulums, both rods change length during the swing |
| 4 | Gathers 1,600 new steps and fits those alone. It uses the new plan only if the alarm went off |

The rods become 15 to 30% longer or shorter. The learner is not told whether or when. The alarm goes off when 4 of the last 8 steps do not match what its equation predicts.

Other plans are tested from the same moment with the same sensor noise. Those tests never feed back to the learner.

## Scores

**The four attempts**

| | Attempt 1 | Attempt 2 | Attempt 3 | Attempt 4 |
|---|---:|---:|---:|---:|
| Settled | 64.06% | 93.75% | 54.69% | 92.19% |
| Upright at handoff | 67.19% | 93.75% | 54.69% | 92.19% |
| Held for 2 s | 64.06% | 93.75% | 54.69% | 92.19% |
| Overspeed | 4.69% | 0% | 15.62% | 4.69% |
| At rest before launch | 100% | 100% | 100% | 98.44% |

**Attempt 4, from the same moment**

| | Alarm decides | Keep old plan | Always use new plan |
|---|---:|---:|---:|
| All: settled | 92.19% | 48.44% | 92.19% |
| Rods changed | 90.62% | 3.12% | 90.62% |
| Longer rods | 81.25% | 6.25% | 81.25% |
| Shorter rods | 100% | 0% | 100% |
| Rods unchanged | 93.75% | 93.75% | 93.75% |
| Rescued, of all pendulums | 43.75% | 0% | 43.75% |
| Lost, of all pendulums | 0% | 0% | 0% |

**Everything else**

| | Count | Rate |
|---|---:|---:|
| Attempt 2 settled, revised plan | 60 of 64 | 93.75% |
| Attempt 2 settled, first plan from the same moment | 43 of 64 | 67.19% |
| Settled on attempt 1 | 41 of 64 | 64.06% |
| Settled at least once by attempt 2 | 60 of 64 | 93.75% |
| Settled at least once by attempt 4 | 61 of 64 | 95.31% |
| Rods will change: attempt 2 settled | 30 of 32 | 93.75% |
| Rods change during attempt 3: settled | 5 of 32 | 15.62% |
| Rods unchanged: attempt 2 settled | 30 of 32 | 93.75% |
| Rods unchanged: attempt 3 settled | 30 of 32 | 93.75% |
| Settled on 2, failed 3, settled on 4 | 23 of 32 | 71.88% |
| Settled on 2, 3 and 4 despite the change | 5 of 32 | 15.62% |
| Change detected | 32 of 32 | 100% |
| Detected within 12 steps, 0.24 s | 32 of 32 | 100% |
| Alarm before the change | 0 of 32 | 0% |
| False alarm on attempt 3 | 0 of 32 | 0% |
| False alarm on attempt 2 | 0 of 64 | 0% |
| First equation within 10% | 29 of 64 | 45.31% |
| Revised equation within 10% | 64 of 64 | 100% |
| Changed rods: new equation within 10% | 30 of 32 | 93.75% |
| Changed rods: old equation within 10% | 0 of 32 | 0% |
| First plan consistent with its equation | 51 of 64 | 79.69% |
| Revised plan consistent | 59 of 64 | 92.19% |
| New plan consistent | 58 of 64 | 90.62% |
| Overspeed while exploring | 0 of 64 | 0% |
| Overspeed while braking | 0 of 64 | 0% |
| Overspeed during any attempt | 14 of 64 | 21.88% |

A version with no detector scored 0 on every alarm measure, as it must.


## The film

It shows the first pendulum in block zero whose rods change, chosen by rule before the run, whatever happened.

| | |
|---|---|
| Subject | Seed 13900000, pendulum 2 counting from zero, tip load 0.708 kg |
| Rods | 0.400 and 0.300 m, changing to 0.336 and 0.240 m |
| Change | Step 5,093, 101.86 s |
| Alarm | Step 5,097, 101.94 s, 80 ms later |
| Attempt 1 | Settled, ended at 27.44 s |
| Attempt 2 | Settled, ended at 88.64 s |
| Attempt 3 | Missed, ended at 105.84 s |
| Attempt 4 | Settled, ended at 167.04 s |
| Format | AVI, Motion PNG, 768 × 432, no sound. The MP4 check reported that a rendering dependency (Pillow) was missing, so the requested alternative was used |
| File | `learning-to-swing.avi`, 18,318,570 bytes, kept locally |
| Frames | 1,332 at 25 per second, 53.28 s |
| SHA-256 | `a99d6ab28779d03af37f6198f4cfc9c2586149512c2f71a114ec8894020746e9` |

Swings and holds play at real speed. Exploring plays at 6× and braking at 8×. The [example model](model.json) holds the full recording, so the film can be made again without repeating the run. A smaller H.264 copy of the same frames was also made locally for the project owner.

## All 46 paired comparisons

Percentage points, ± one standard error. A positive number means the first was higher, which is not always better. ~ marks inconclusive.

| | Difference |
|---|---:|
| Settled, attempt 1 − attempt 2 | −29.69 ± 4.69 |
| Settled, attempt 1 − attempt 3 | +9.38 ± 5.98 ~ |
| Settled, attempt 1 − attempt 4 | −28.12 ± 5.04 |
| Upright at handoff, attempt 1 − attempt 2 | −26.56 ± 4.25 |
| Upright at handoff, attempt 1 − attempt 3 | +12.50 ± 5.10 |
| Upright at handoff, attempt 1 − attempt 4 | −25.00 ± 4.56 |
| Held for 2 s, attempt 1 − attempt 2 | −29.69 ± 4.69 |
| Held for 2 s, attempt 1 − attempt 3 | +9.38 ± 5.98 ~ |
| Held for 2 s, attempt 1 − attempt 4 | −28.12 ± 5.04 |
| Overspeed, attempt 1 − attempt 2 | +4.69 ± 2.52 ~ |
| Overspeed, attempt 1 − attempt 3 | −10.94 ± 3.93 |
| Overspeed, attempt 1 − attempt 4 | +0.00 ± 3.95 ~ |
| At rest before launch, attempt 1 − attempt 2 | +0.00 ± 0.00 ~ |
| At rest before launch, attempt 1 − attempt 3 | +0.00 ± 0.00 ~ |
| At rest before launch, attempt 1 − attempt 4 | +1.56 ± 1.56 ~ |
| Settled at least once by attempt 2 − settled on attempt 1 | +29.69 ± 4.69 |
| Settled at least once by attempt 2 − settled at least once by attempt 4 | −1.56 ± 1.56 ~ |
| Settled on 2, failed 3, settled on 4 − settled on 2, 3 and 4 despite the change | +56.25 ± 11.97 |
| Attempt 2 settled, revised plan − attempt 2 settled, first plan from the same moment | +26.56 ± 4.25 |
| Rods will change: attempt 2 settled − rods change during attempt 3: settled | +78.12 ± 6.40 |
| Rods unchanged: attempt 2 settled − rods unchanged: attempt 3 settled | +0.00 ± 0.00 ~ |
| Change detected − no detector | +100.00 ± 0.00 |
| Detected within 12 steps, 0.24 s − no detector | +100.00 ± 0.00 |
| Alarm before the change − no detector | +0.00 ± 0.00 ~ |
| False alarm on attempt 3 − no detector | +0.00 ± 0.00 ~ |
| False alarm on attempt 2 − no detector | +0.00 ± 0.00 ~ |
| All: settled, alarm decides − keep old plan | +43.75 ± 2.80 |
| All: settled, alarm decides − always use new plan | +0.00 ± 0.00 ~ |
| Rods changed, alarm decides − keep old plan | +87.50 ± 5.59 |
| Rods changed, alarm decides − always use new plan | +0.00 ± 0.00 ~ |
| Rods unchanged, alarm decides − keep old plan | +0.00 ± 0.00 ~ |
| Rods unchanged, alarm decides − always use new plan | +0.00 ± 0.00 ~ |
| Longer rods, alarm decides − keep old plan | +75.00 ± 11.18 |
| Longer rods, alarm decides − always use new plan | +0.00 ± 0.00 ~ |
| Shorter rods, alarm decides − keep old plan | +100.00 ± 0.00 |
| Shorter rods, alarm decides − always use new plan | +0.00 ± 0.00 ~ |
| Rescued, of all pendulums, alarm decides − keep old plan | +43.75 ± 2.80 |
| Rescued, of all pendulums, alarm decides − always use new plan | +0.00 ± 0.00 ~ |
| Lost, of all pendulums, alarm decides − keep old plan | +0.00 ± 0.00 ~ |
| Lost, of all pendulums, alarm decides − always use new plan | +0.00 ± 0.00 ~ |
| First equation within 10% − revised equation within 10% | −54.69 ± 6.13 |
| Changed rods: new equation within 10% − changed rods: old equation within 10% | +93.75 ± 4.27 |
| First plan consistent with its equation − revised plan consistent | −12.50 ± 3.23 |
| First plan consistent with its equation − new plan consistent | −10.94 ± 3.20 |
| Overspeed while exploring − overspeed while braking | +0.00 ± 0.00 ~ |
| Overspeed while exploring − overspeed during any attempt | −21.88 ± 6.40 |

## Run

| | |
|---|---|
| Status | complete, 16 of 16 blocks, 256 attempts on 64 pendulums |
| Reviewed code | `68b9939900d6ddf0c22a6cf81553b1465000a7bc` |
| Tests | All 19 passed, none skipped, including CUDA |
| CPU and CUDA smoke comparison | 265,840 integer costs identical, reference digest matched |
| Checks after the run | Totals, rates and paired statistics recomputed for all 16 blocks |
| CPU replay | **Block zero only, as requested.** All 72 scores were identical and the saved model was reproduced exactly. Block 9 is left for the separate reviewer |
| Time | 60.7 s from the start of smoke, 67 s estimated for the full stage |
| Compute, all blocks | 51.32 s wall, 51.33 s CPU |
| Simulation, fitting and scoring, CPU | 45.58 s |
| Ranking candidates, CUDA, including transfers | 5.60 s |
| Parity fixture | 0.14 s |
| Peak memory | 2 MiB CUDA reserved, 793 MiB host |

The replay used the same machine and libraries.

## Limits

- **People supplied the schedule.** The four attempts, when to explore, when to brake and when to check for a change were all fixed in advance. It was not tested on changes at other times.
- People also supplied the braking rule, the way it explores, the planning method and the form the equation could take.
- Learning and the alarm used sensors 20 times more accurate than those used for balancing.
- The rods change length instantly, which is not how a real mechanism would behave.
- Time spent computing between phases is not counted in the simulated time.
- Total simulated time was 64 × 167.04 s, about 2.97 hours. Only 16 pendulums had longer rods and 16 shorter.
- No correction was made for multiple comparisons.
