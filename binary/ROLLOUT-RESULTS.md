# 066 · Eight predictions from four readings

[Study plan](ROLLOUT.md) · [Host report](../results/066-integer-rollout/report.md) · [Every forecast](../results/066-integer-rollout/evidence.json) · [Independent check](rollout-results/review.json) · [Next study](RULES.md)

**The integer model sustained an eight-step forecast on its own.** Across the final four steps, every input reading came from an earlier prediction. Mean absolute angle error was 53.32 milliradians, about 3.1 degrees. At 0.64 seconds, the learner placed both joints within 100 mrad of their measured angles under both motor plans on 677 of 1,024 simulated pendulums (66.11%).

The entire path was harder. **457 pendulums (44.63%) stayed within tolerance at all eight steps.** Of the 677 final successes, 220 had missed earlier. A model planning a motion with a clearance constraint could care about those intermediate misses.

## How the model kept going

Each of 4,096 training bodies per block supplied a single 80 ms transition. For each proposed push, the learner found the 15 closest sensor histories by counting differing bits. It took the middle change in each angle and speed, updated its four readings and repeated. The two plans started with four identical commands and then split into four left or four right pushes. Each test body contributed one pair of paths.

| Method | Mean error at steps 5–8, mrad | Final error, mrad | Final successes | Whole-path successes |
|---|---:|---:|---:|---:|
| Integer memory | 53.32 | 55.17 | 677 | 457 |
| Initial lookup repeated | 287.22 | 366.51 | 4 | 0 |
| Ignore the push | 113.08 | 131.71 | 5 | 0 |
| Hold initial angles | 181.11 | 192.78 | 1 | 0 |
| Keep initial speeds | 708.26 | 861.77 | 0 | 0 |
| Full readings for neighbor search | 52.47 | 55.42 | 664 | 480 |
| Shared motor response per step | 51.67 | 53.64 | 711 | 474 |
| Fresh observations after each step | 20.26 | 17.03 | 1,018 | 876 |

The primary test passed. Error over steps 5–8 cleared the 100 mrad limit and beat the four simple controls by more than two paired standard errors. Final success cleared 50%. A separate diagnostic that received real readings after each prediction reduced error by 33.07 ± 1.11 mrad over steps 5–8.

## The choice of push mattered

Under the [R178 bound](ROLLOUT.md#when-would-forgetting-the-push-force-an-error), giving the same final answer to both plans costs at least half the distance between the two measured endings. Averaging that bound gave 125.09 mrad. The model came in 69.93 ± 1.48 mrad below that floor. Its error in the final right-minus-left difference was 54.47 mrad, beating the repeated lookup by 79.92 ± 2.07 and ignoring the push by 195.72 ± 1.51.

Only 96 bodies could possibly pass both plans with a common answer. **On the other 928, the model passed 594 final tests (64.01%) and 387 whole paths.** This breakdown was chosen after scoring. For each of those 928 bodies, at least one joint ended more than 200 mrad apart under the two plans. No single angle could land within 100 mrad of both.

## A shared response remained competitive

As in [065](TRAVEL-RESULTS.md), the test for a benefit from varying the motor response by history failed. Keeping the forecast midpoint and using one learned difference between pushes per coordinate at each step reduced error over steps 5–8 by **1.65 ± 0.29 mrad**. The resulting final difference between branches can still vary as each path evolves. The improvement in final difference error was inconclusive at 0.79 ± 1.21 mrad. A post-run comparison found 90 final successes unique to the shared response and 56 unique to the original memory.

Full readings improved steps 5–8 error by 0.86 ± 0.53 mrad, an inconclusive difference within the planned 5 mrad margin. They also improved final difference error by 1.67 ± 0.79 mrad and whole-path success by 2.25 ± 0.92 percentage points, both adverse for the integer model. Each ± value gives one paired standard error over 16 blocks. The exploratory decisions use a two-standard-error threshold with no multiple-testing correction.

## Verification and limits

The host replayed block zero. We independently replayed only block 13 on CPU. All 48 counts, 28,672 prediction bytes, 4,096 observation bytes, starting histories, commands and the full predicted-state digest matched exactly. Using the saved records for all 16 blocks, we checked 48 totals, 42 paired rate comparisons, every error table and the common-answer bound.

Only angular accuracy was scored. The predicted rates drove later steps. This test used two torque values on unfamiliar bodies from the training ranges. It leaves open longer horizons, closed-loop control and performance outside those ranges. Sharing the common history reduced searches from 16 to 11 per pair. Timing and energy savings remain unmeasured.
