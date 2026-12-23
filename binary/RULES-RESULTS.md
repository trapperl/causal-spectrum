# 067 · A world model in 1,488 bytes of learned tables

[Design](RULES.md) · [Host report](../results/067-integer-rules/report.md) · [Raw predictions](../results/067-integer-rules/evidence.json) · [Timing samples](../results/067-integer-rules/cost.json) · [Independent checks](rule-results/review.json) · [Standalone replay](rule-results/replay.py)

**The integer rules cut average angle error by 20.1% versus searching 4,096 examples.** This comparison uses the same training examples, new simulated pendulums and command sequences within 067. Over steps 5–8 the model had only its own predictions in its history. Its mean absolute error was 41.51 milliradians, about 2.38 degrees.

Every 80 ms the model chooses one entry from each of 16 small tables, adds the motor contribution and updates the angles and speeds. It discards the training examples after fitting. The rule uses integer arithmetic and no neural network, backpropagation, matrix products or physics equations. The test bench uses floating point for the simulated world, sensor conversion and analysis.

## Accuracy over eight steps

Each of 1,024 bodies followed two plans. The first four commands were shared, then the two futures split left and right. To pass, both joint angles had to be within 100 mrad of the measured values under both plans. The experiment lasted 0.64 seconds per plan.

| Method | Fitted arrays, bytes | Error at steps 5–8, mrad | Pass at step 8 | Pass at every step |
|---|---:|---:|---:|---:|
| **Rules, 4 snapshots × 8 levels** | **1,488** | **41.51** | **807 (78.81%)** | **579 (56.54%)** |
| Rules, latest snapshot × 8 levels | 384 | 41.09 | 868 (84.77%) | 635 (62.01%) |
| Rules, 4 snapshots × 32 levels | 6,096 | 38.01 | 880 (85.94%) | 698 (68.16%) |
| Search | 90,560 | 51.97 | 699 (68.26%) | 487 (47.56%) |
| Search with a shared motor response | 90,560 | 50.78 | 709 (69.24%) | 514 (50.20%) |

Array sizes for the two rule variants follow from their dimensions. The search rows count the fitted memory. The shared-response comparison also computes a correction from its training labels. Neither array sizes nor timing here include all runtime memory.

The primary model reduced late error by 10.46 ± 0.64 mrad versus search and 9.27 ± 0.59 versus search with a shared response. It met the prespecified accuracy, storage and replay requirements. **228 of its 807 final successes had gone outside tolerance earlier.** That distinction matters if a controller must avoid a bad intermediate position.

The extra three snapshots gave no clear improvement in late error. The latest snapshot alone had a 5.47 ± 1.53 percentage point advantage on whole paths. Finer tables reduced late error by 3.50 ± 0.48 mrad and raised whole-path success by 11.62 ± 1.40 points, at the cost of exceeding the primary model's 2 KiB budget.

## Where the rules still struggle

Giving both plans a single answer could pass on at most 92 bodies. Its mean final error would be at least 124.46 mrad by the [common-answer bound](ROLLOUT.md#when-would-forgetting-the-push-force-an-error). The rules achieved 42.69 mrad. They clearly used the command.

Predicting **how much the command changes the outcome** was harder. The rules' error in the final right-minus-left difference was 54.81 mrad. That was 2.32 ± 0.80 mrad worse than search with a shared response. Against ordinary search the loss of 1.99 ± 1.12 was inconclusive.

An exploratory check after scoring helps explain the difference. For each joint, average its two final angles to get the midpoint, then subtract the left ending from the right to get the signed gap. Against search with a shared response, the rules predicted the midpoint more accurately by 12.64 ± 1.12 mrad. Their gap error was worse by 6.29 ± 1.07 mrad at the shoulder. The 1.66 ± 1.07 mrad improvement at the elbow was inconclusive. The model can locate the center of the two possible endings while misjudging their separation.

For another check, take the standard deviation of the signed shoulder gap across the 64 cases in each block and average those 16 values. It was 63.24 mrad in the observations, 20.74 for the main rules and 12.19 for the finer rules. The finer rules had the best whole-path accuracy but captured little of this variation. Cases differ in prior motion and commands as well as physical properties.

## Cost on the host CPU

One thread, separate development data, independent eight-step forecasts and seven alternating timing trials after warmup. These comparisons cover the primary rules and the ordinary search. The timing test used CPU for both methods. CUDA accelerated the search comparisons in the separate accuracy study.

| Measurement | Rules | Search |
|---|---:|---:|
| Fitted array payload | 1,488 B | 90,560 B |
| Compact JSON for the development model | 2,608 B | 77,103 B |
| Fit, one trial | 24.68 ms | 1.03 ms |
| One plan, median | 0.120 ms | 1.833 ms |
| Batch of 16 plans, median | 0.193 ms | 18.090 ms |

The rules used 1.64% of the array storage required for search. The CPU processed one plan 15.2 times faster and a batch of 16 plans 93.7 times faster. Using the single fit measurements and median inference times, the additional fit cost would be recovered after about 14 single-plan calls or two batches of 16. These are estimates for this implementation and hardware. No energy or GPU speed comparison was made.

## Independent verification

The host replayed block zero. Our assigned CPU replay of block 5 matched all 48 counts, 28,672 prediction bytes, 4,096 observation bytes, initial histories, plans and the full predicted-state digest. All 16 blocks passed the audit. We checked the 48 totals, 42 paired rate differences, 80 error entries and the common-answer bound against the stored records. We also recomputed the four CPU medians from 28 raw times.

Each ± value is one paired standard error across 16 independent blocks. The study treats a difference beyond two standard errors as supported or adverse, using unrounded values. There is no multiple-comparison adjustment. Results cover two torque values and new bodies drawn from the training ranges. Accuracy scores cover angles. Predicted speeds feed later steps.

### Run the parameters without the training set

From the repository root, use Python 3.12 and the standard library alone.

~~~sh
python -I -S binary/rule-results/replay.py
~~~

This independent implementation packs the block-zero thresholds, table entries and command terms into a 1,488-byte buffer. It reproduces all 128 eight-step paths from that buffer, the starting readings and the commands. It checks every saved angle and a digest covering both angles and both rates. Code, inputs and working space are additional to the parameter count.

## Next test

**Combine the latest snapshot with 32 levels per reading.** This combination was absent from 067. Four sets of 31 thresholds need 496 bytes, four 32-entry tables need 1,024 bytes and the two motor offsets need 16. That totals 1,536 bytes, only 48 more than the primary model. Test it on fresh bodies against all three rule variants. Keep whole-path accuracy and shoulder response error separate so an improvement in one cannot hide a loss in the other.
