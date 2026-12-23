# 007 · Calibration

**The checked policy cost much less than the original, but checking was not what helped.** Its paired gain over the original was +10.33 ± 0.21 points per task (± one block standard error), positive in all 128 blocks. A policy with the same extra practice and no fresh checks gained +10.38 ± 0.21. Freezing a formula and checking it did slightly worse than refitting on matched questions, by 0.045 ± 0.013 points.

**The checked policy did beat declining everything, narrowly,** by 0.34 ± 0.03 points. It got there mostly by answering less. Correct answers fell from 65,411 to 32,649.

[Summary](summary.json) · [Smoke](smoke.json) · [Request](../../requests/007-calibration.md) · [Design](../../binary/TRUST.md)

## All tasks

A wrong formula costs 100, declining 30 and each question 1. Each row covers 327,680 test tasks.

| Policy | Answered | Correct | Wrong | Accuracy when answered | Mean questions | Mean cost |
|---|---:|---:|---:|---:|---:|---:|
| Original policy from 006 | 39.2% | 65,411 | 63,186 | 50.9% | 2.48 | 39.99 |
| Extra practice, no fresh checks | 13.6% | 34,469 | 9,968 | 77.6% | 0.63 | 29.61 |
| Extra practice, refit on new rows | 13.4% | 34,028 | 9,746 | 77.7% | 0.64 | 29.61 |
| Extra practice, frozen and checked | 12.9% | 32,649 | 9,579 | 77.3% | 0.60 | 29.66 |
| Checked, clean known tasks weighted 4× | 28.6% | 61,102 | 32,700 | 65.1% | 1.36 | 32.76 |
| Best on development tasks | 13.4% | 33,942 | 9,824 | 77.6% | 0.62 | 29.61 |
| Stop at first unique fit | 31.1% | 62,064 | 39,939 | 60.8% | 2.45 | 35.30 |
| Always decline | 0.0% | 0 | 0 | – | 0.00 | 30.00 |

Fresh checks start after the fourth question. The checked policy used 39,320 of its 196,208 questions there, about 0.12 per task, so the checks were rarely exercised. Development scores selected exposed in 56, refit in 44, checked in 28 of 128 blocks.

## Paired comparisons

Positive gains mean lower cost for the first policy.

| Comparison | Cost gain | Blocks won |
|---|---:|---:|
| Checked against original | +10.330 ± 0.209 | 128 / 128 |
| Extra practice against original | +10.379 ± 0.207 | 128 / 128 |
| Checked against refit | −0.045 ± 0.013 | 47 / 128 |
| Weighted against checked | −3.100 ± 0.033 | 0 / 128 |
| Selected against original | +10.372 ± 0.206 | 128 / 128 |
| Checked against always decline | +0.344 ± 0.028 | 112 / 128 |

## By condition

Each condition has 32,768 tasks. No answer can be correct on the last four, because the library cannot express them.

| Condition | Original correct / wrong | Extra practice correct / wrong | Checked correct / wrong | Weighted correct / wrong |
|---|---:|---:|---:|---:|
| Known recipe, clean | 277 / 3 | 267 / 1 | 274 / 1 | 25,794 / 72 |
| Extended recipe, clean | 22,238 / 1 | 11,722 / 1 | 10,955 / 1 | 13,517 / 23 |
| One false example | 24,499 / 1,608 | 21,234 / 499 | 20,244 / 476 | 20,278 / 1,045 |
| Noisy readings | 18,388 / 3,683 | 1,237 / 267 | 1,167 / 264 | 1,406 / 395 |
| Single-row exception | 0 / 6,639 | 0 / 5,519 | 0 / 5,305 | 0 / 24,592 |
| Average | 0 / 16,706 | 0 / 352 | 0 / 358 | 0 / 459 |
| Median | 0 / 15,839 | 0 / 3,046 | 0 / 2,871 | 0 / 5,364 |
| Modular difference | 0 / 18,674 | 0 / 250 | 0 / 270 | 0 / 305 |

- **Unfamiliar operations:** wrong answers across average, median and modular difference fell from 51,219 to 3,499. Extra practice alone reached 3,648. Practising on two other outside operations therefore transferred to three that were never practised. Median remained the hardest.
- **The price was real:** on the four conditions the library can express, the checked policy cost 24.01 against 20.24 for the original. It also answered only 275 of 32,768 clean known tasks.
- **Weighting traded one failure for another:** it raised correct answers on clean known tasks to 25,794, a cost gain of +21.45 ± 0.12. Wrong answers on single-row exceptions rose from 5,305 to 24,592, a cost change of −42.56 ± 0.26. Overall it cost 32.76, more than declining everything.
- **Twins:** the checked policy declined 65,494 of 65,536 and gave 33 wrong answers. The weighted policy gave 445. Pairs are dependent.

## Run

| | |
|---|---|
| Status | complete, 128 of 128 blocks |
| Code | `c4e9b53c98025b8f3a211ee3f4c435306cf1cbdf` |
| Tests | All 20 study tests and 27 underlying tests passed, including CUDA |
| CPU and CUDA smoke comparison | 19,936 outputs identical, reference digest matched |
| CPU replay after the run | Blocks 19, 56, 65 and 84, drawn at random, matched every digest and score |
| Timing block | 1.19 s, 215.9 books per second |
| Time | 211 s from the start of smoke, 247 s estimated for the full stage |
| Peak memory | 198 MiB CUDA reserved, 1,230 MiB host |

The repository owner asked for queued studies to run at the same time. This one shared the GPU with 003 and 004, from its own checkout with its own lock file. Timings include that contention. The replay used `trust_verify.py` on the same machine, so a replay elsewhere is still worthwhile.

## Limits and a possible next step

- A clean known recipe and a recipe with one hidden exception can look the same on every row the learner may read. More checks of accessible rows cannot separate those cases, which likely explains the trade seen with weighting.
- The mix of conditions sets the balance between answering and declining. A policy tuned to this mix may be wrong for another.
- Reporting how many of the 64 rows a formula gets right, or answering row by row, would show whether near-correct formulas are useful where exact ones are out of reach.
