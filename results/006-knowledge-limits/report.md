# 006 · Knowledge limits

**The primary comparison was inconclusive, and always declining was cheaper than the learned policy.** Learned stopping improved mean cost over the selected fixed question count by 0.11 ± 0.22 points (± one block standard error). Always declining costs 30.00 per task. The learned policy cost 32.04, worse by 2.04 ± 0.12.

**The policy did not reliably recognize the edge of its knowledge.** It answered 48.4% of tasks that used an averaging operation absent from training, and every one of those answers was wrong.

[Summary](summary.json) · [Smoke](smoke.json) · [Request](../../requests/006-knowledge-limits.md) · [Design](../../binary/BOUNDARIES.md)

## All tasks

Costs are 100 for a wrong formula, 30 for declining and 1 per question. Each row covers 262,144 test tasks. A positive gain favors the learned policy.

| Policy | Answered | Correct | Wrong | Accuracy when answered | Mean questions | Mean cost | Learned policy's gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Learned stopping | 35.4% | 65,074 | 27,837 | 70.0% | 2.06 | 32.04 | – |
| Selected fixed count | 25.4% | 44,873 | 21,626 | 67.5% | 1.52 | 32.16 | +0.11 ± 0.22 |
| Stop at first unique fit | 34.6% | 62,221 | 28,607 | 68.5% | 2.93 | 33.45 | +1.40 ± 0.12 |
| Learned, random questions | 12.7% | 24,492 | 8,753 | 73.7% | 0.85 | 30.39 | -1.66 ± 0.12 |
| Always decline | 0.0% | 0 | 0 | – | 0.00 | 30.00 | -2.04 ± 0.12 |
| Always answer | 100.0% | 141,099 | 121,045 | 53.8% | 8.00 | 54.18 | +22.13 ± 0.13 |
| Always answer, original recipes | 100.0% | 65,712 | 196,432 | 25.1% | 8.00 | 82.93 | +50.89 ± 0.12 |

The learned policy did beat stopping at the first unique fit and both forced-answer controls. The version trained with random questions cost less than the version with chosen questions, mainly because it answered less often. The selected fixed count varied from 0 to 4 across blocks.

The learned policy used an extended recipe 60,990 times. It repaired 46,239 initially wrong answers and spoiled 623 initially correct ones.

## By condition

Learned policy, 32,768 tasks per row.

| Condition | Answered | Correct | Wrong | Mean questions | Mean cost |
|---|---:|---:|---:|---:|---:|
| Known recipe, clean | 1.1% | 343 | 2 | 0.05 | 29.74 |
| Extended recipe, clean | 68.0% | 22,279 | 1 | 2.91 | 12.52 |
| One false example | 79.8% | 24,626 | 1,531 | 2.07 | 12.80 |
| Noisy readings | 65.5% | 17,822 | 3,635 | 4.63 | 26.08 |
| Hidden exception | 20.8% | 0 | 6,808 | 0.57 | 45.11 |
| Averaging, absent from training | 48.4% | 0 | 15,852 | 4.91 | 68.77 |

- **It rejected clean known goals far too often.** It answered 345 of 32,768. Stopping at the first unique fit answered 85.9% of them with no errors.
- **Hidden exceptions:** 6,808 wrong answers, 20.8% of cases. The unique-fit rule was much worse here, with 21,600.
- **Unfamiliar averaging:** 15,852 wrong answers, more than half of the policy's 27,837 errors. Of these, 15,694 used an extended recipe. The policy asked 4.91 questions per task on average, so it was not short of evidence.
- **Where the library can represent the truth,** the first four conditions together, the learned policy cost 20.29 against 30 for declining. The unique-fit rule cost 19.92 and always answering cost 17.59. On the two conditions outside the library the learned policy cost 56.94.

## Twins

The 65,536 twin tasks form 32,768 pairs with identical observable histories and different truths. The learned policy declined 65,524 and answered 12, with 4 correct and 8 wrong. The runner confirmed identical histories and actions within every pair. Pairs are dependent, so use the block standard errors in the summary.

## Run

| | |
|---|---|
| Status | complete, 128 of 128 blocks |
| Code | `8b7296cd3a9f131b042f6a10c9412151d2be0758` |
| Tests | All 27 passed, including CUDA |
| CPU and CUDA smoke comparison | 13,172 outputs identical, reference digest matched |
| Timing block | 0.54 s, 477.1 books per second |
| Time | 144 s from the start of smoke, 147 s estimated for the full stage |
| Peak memory | 200 MiB CUDA reserved, 1,207 MiB host |

The repository owner asked for the queued studies to run at the same time. This one shared the GPU with 003 and 004, from its own checkout with its own lock file. Timings include that contention and should not be used as single-job estimates. The seeds, code and stopping rules were unchanged.

## Limits and a possible next step

- The overall cost depends on the mix of conditions, which was fixed at one eighth each. Half of the test tasks were twins or outside the library, where declining is the best available choice.
- Training included hidden exceptions and twins but no averaging tasks. The policy appears to treat a good fit by an extended recipe as evidence of truth, even when the library is missing the operation.
- A useful follow-up would add a separate signal that no stored recipe explains the data well, and test it on several held-out operations.
