# Persistent memory and the timing of a second look

## Question and data

Can a controller recover useful answers by deciding which unresolved observations deserve attention and when to spend a limited budget? Start from the 225 open cases in the [two-sensor experiment](ACTIVE.md). These include 45 eight-sector cases and 180 continuous controls. The outcomes of the earlier study are known. This is a follow-up on a known queue with fresh measurements, not a blinded replication on new scenes.

Replay the original frozen controller to the point of deferral. Store only the requested sensor histories, enriched with an angular statistic recomputed from those same views. Each case receives a seeded random opaque identifier. Retain no truth, family, simulator identifiers, future sensor readings or unrequested prefixes in the persistent database. The controller scores one history at a time. No matching between twins is allowed. Reopen the SQLite database after each round and test restarting in a separate process.

## Learning without answer labels

The old calibration queue has almost no successful late answers. Train instead on hypothetical pauses at every rejected prefix before the first acceptance of the same sensor, including terminal failures. Use the previous calibration split of 2, 5 and 7 sectors and smooth responses. Generate independent follow-ups on that sensor at each of three qualities. A fresh pass of the frozen 0.4300 evidence threshold is the target. The fit sees no true count, class identity or scoring label. All variants retain the original spectral estimator and frozen JEPA features.

The primary regressor uses spectral and geometric diagnostics, change features and a circular statistic. Standardize the two leading principal components, compute each projected point's angle and take the largest magnitude of the mean complex harmonic at orders 3 through 16. Store the peak and its order. Set both to zero if the retained rank is below two. A common rotation does not change the magnitude. This feature is tailored to the simulator's circular geometry.

## Timing and cost

Each of six later rounds offers either A or B to the whole queue. Each sensor is offered once at noise 0.10, 0.30 and 0.50. Use a separate blank reference to gauge current quality. The policy knows the number of rounds per sensor and calibration conditions. It cannot see the order of future offers or the candidate readings before selection. Score all 720 permutations of the same six offers, including a preselected example for persistence. These replays change timing, not the number of independent scenes.

The primary budget is 45 new readings, one fifth of the queue, at most 30 per round. A reading measures all 512 events in a case on the available sensor, independent of earlier noise. Sensor setup and reference readings are shared across the queue and excluded from this cost. Each reading stands alone for the original acceptance check. The memory affects search and scheduling. A failed attempt remains in the history. An accepted count closes the item permanently.

Predict the probability of a threshold pass at each calibrated quality. Compare the current prediction with the value of waiting, starting at the earlier price of 0.04 and backing up the maximum of the pass probability and the wait value over equally weighted calibration qualities for each remaining offer on this sensor. This is an approximate independent-draw model. The actual six offers are shuffled without replacement. Spend only when a score clears the price and meets or exceeds the estimated wait value. Prioritize higher scores within a round. Using the full budget is optional.

## Controls

Compare with the same predictor spending immediately, a policy with no quality signal, removing angular features or change features, the learned ranking restricted to the best calibration condition, and simple rankings by stored evidence, eigenvalue gap and angular concentration on the clearest calibration condition. Give random ranking and simple rules the same round allocations as the learned controller in additional diagnostic checks. Report exact recoveries, false commitments, unresolved items, spend, timing sensitivity and performance at smaller and larger budgets. A pass counts as correct only when the measured sensor actually carries discrete sectors and the count is right. Retain misses in the denominator. Avoid interpreting outcomes as evidence of open-ended reasoning or real-world performance.
