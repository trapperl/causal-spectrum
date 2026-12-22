# When should a model return to an unresolved observation?

**The controller recovered 32.39 of 45 missing counts on average with 45 new readings.** Using the same predictor at the earliest opportunities recovered 12.37. Waiting for the best calibration condition and then using the learned ranking worked best, at 37.00. With a higher limit of 90, the original learned policy recovered all 45 in every order and used about 63 readings on average.

[Protocol](MEMORY_PROTOCOL.md) · [Results](results/memory.json) · [Restart log](results/memory-example.json) · [Schedule scores](results/memory-orders.json) · [Calibration](results/memory-training.json) · [Reproduce](#reproduce)

![Recovery under different scheduling rules and six separately restarted rounds.](results/when-to-revisit.png)

The [associative memory follow-up](ASSOCIATION.md) tests whether new, anonymous batches can find and resolve cases from this queue.

## What the model remembered

The [previous controller](ACTIVE.md) left 225 of 540 synthetic cases open. Each case contains 512 matched events. In 16 cases sensor A could reveal eight groups, in 29 sensor B could reveal eight, and in 180 neither sensor had discrete groups. These were known cases from the earlier experiment. The new readings use independent noise. None of these case labels entered the selection policy.

The [SQLite store](memory_store.py) assigns each unresolved case an opaque identifier and keeps both sensors' observed spectral histories. A failed revisit appends its measurement. A passing result closes that case. A transaction records the requests, scores and observations together, even when a round makes no requests. The store omits hidden labels, future measurements, unrequested control views and raw images. We reconstructed one new angular statistic from the original views the controller actually requested.

## What changed across six restarts?

One later round makes one sensor available for the whole queue. A separate blank image estimates noise before any request. The controller sees that gauge, the sensor, its histories and the remaining budget. It can wait, or request up to 30 readings. The full budget of 45 is one fifth of the queue. Each request measures all 512 events for one case on one sensor. A repeated request also costs one. Setup and blank readings are shared and excluded. This cost differs from the switch charges in the previous experiment.

The following order was selected by a fixed seed. Each row ran in a new Python process and reloaded the same database.

| Round | Sensor | Gauge | Readings | Counts recovered |
|---|---|---|---:|---:|
| 1 | B | noisy | 0 | 0 |
| 2 | B | medium | 8 | 0 |
| 3 | B | clear | 30 | 29 |
| 4 | A | medium | 2 | 0 |
| 5 | A | noisy | 0 | 0 |
| 6 | A | clear | 5 | 5 |

The controller spent 45 readings across 38 distinct cases. It recovered 34 counts without a false commitment and preserved 191 open cases, including all 180 continuous controls. It skipped both noisy rounds. The ten readings on medium-quality rounds yielded no answers.

## What did waiting and memory contribute?

We replayed all 720 orders of the same six opportunities. Means and ranges describe sensitivity to order. The cases and sensor readings are shared across orders. The number of independent scenes is unchanged. Random controls use one seeded draw per order. The last column counts false commitments across all replays, including spurious counts on continuous cases.

| Rule | Mean recovered / 45 | Range | Mean readings | Total false |
|---|---:|---:|---:|---:|
| **Learned priorities and timing** | 32.39 | 16–43 | 45.00 | 0 |
| Without angular features | 10.39 | 0–14 | 45.00 | 0 |
| Latest observation only | 35.23 | 21–43 | 45.00 | 0 |
| Same predictor, spend immediately | 12.37 | 0–43 | 45.00 | 0 |
| Spend immediately, ignore quality | 12.30 | 0–43 | 45.00 | 0 |
| Clearest condition, learned ranking | 37.00 | 31–43 | 45.00 | 0 |
| Clearest condition, angular peak | 36.00 | 29–43 | 45.00 | 0 |
| Clearest condition, eigenvalue gap | 5.50 | 5–6 | 45.00 | 0 |
| Clearest condition, previous evidence | 5.50 | 5–6 | 45.00 | 0 |
| Clearest condition, random ranking | 4.51 | 0–11 | 45.00 | 0 |

The immediate policy fills slots from the first opportunities, ranking by the current predicted pass probability. The blind policy averages those predictions over qualities. The clear rules wait for the quality with the most calibration passes, then fill slots on that sensor. These are deployable controls. The following diagnostic controls instead copy exactly how many readings the primary policy spent in each round and change only the ranking.

| Ranking given the same round budgets | Mean recovered / 45 | Range | Mean readings | Total false |
|---|---:|---:|---:|---:|
| Learned ranking | 32.39 | 16–43 | 45.00 | 0 |
| Angular peak | 31.39 | 14–43 | 45.00 | 0 |
| Eigenvalue gap | 3.75 | 2–6 | 45.00 | 0 |
| Previous evidence | 3.75 | 2–6 | 45.00 | 0 |
| Random | 3.83 | 0–10 | 45.00 | 0 |

**Angular information made the largest difference.** Removing the peak magnitude and order reduced recovery from 32.39 to 10.39. That drop occurred in all 720 orders. Ranking by peak magnitude alone, with the learned round budgets, came within one answer on average of the full model.

**The long history did not help here.** Keeping only the latest observation per sensor recovered 35.23 on average. It tied the full model in 202 orders and did better in the other 518. Both policies still need persistent memory to find the same unresolved cases after a restart.

**The timing error is visible in the calibration data.** Medium-quality readings produced 119 passing targets during calibration. In this eight-group test queue, zero out of 45 informative sensor readings at medium quality passed. All 45 passed at the clearest setting. The controller sometimes spent its limited budget on conditions that had worked for easier group counts. Waiting for the clearest condition was a better rule here. The comparison assumes that a clear opportunity really will arrive.

### How much did a larger budget help?

| Reading limit | Mean spent | Mean recovered / 45 | Range |
|---:|---:|---:|---:|
| 22 | 22.00 | 16.03 | 0–22 |
| 45 | 45.00 | 32.39 | 16–43 |
| 90 | 62.96 | 45.00 | 45–45 |

At the 90-reading limit the controller spent 58–78 readings, with no false commitments. It left the 180 continuous cases open. This result depends on having a clear opportunity on each sensor. The experiment does not establish that further measurements would never help.

## How a stored pattern triggers a revisit

A frozen JEPA provides the change in its 896-dimensional hidden activation. The older [spectral count estimator](COUNTS.md) and its [acceptance rule](STOPPING.md) stay fixed. We trained a separate [predictor](memory_policy.py) of whether a new reading would pass. It never receives a candidate's future features when ranking the queue.

**Circular structure.** The simulator places groups at equally spaced angles in a two-dimensional visual space. We take the two leading principal components of each measured feature matrix and standardize them. At projected angles $\theta_i$, measure the peak

$$
H = \max_{3\leq m\leq16}\left|\frac{1}{n}\sum_{i=1}^n \exp(\mathrm{i}m\theta_i)\right|.
$$

Rotating all observations by the same angle multiplies each complex mean by a unit phase and preserves its magnitude. A reflection conjugates it up to a phase. For equally spaced groups some orders reinforce each other. A smooth circle tends to cancel them. Multiples of the true count can also give peaks. We use the magnitude and peak order as clues, with zero for fewer than two retained modes, and keep the original gate for accepting a count. [Implementation](memory_harmonic.py)

**Prior evidence.** The full model uses the latest proposed count, retained rank, variance ratio, gap, separation, overall evidence, spectral tail and explained variance. It includes angular features and the earlier change diagnostics for membership, subspace and evidence. It also uses the peak, mean and change from the first reading for several indicators on that sensor. The snapshot comparison removes change and history summaries while retaining the latest angular information. Failed new readings update the history. Each fresh reading is scored on its own for commitment.

**Calibration.** The original open calibration queue had only two seven-group cases. We generated hypothetical pauses at every rejected prefix up to first acceptance, including terminal rejections. The 2-, 5- and 7-sector and continuous calibration set supplied 1,822 histories from 589 streams. Each stream received one independent follow-up at each noise level. Several prefixes share the same follow-up outcome. There were 142, 119 and 0 passing prefix targets at noise 0.10, 0.30 and 0.50 respectively. Those totals count prefixes. A pass can be incorrect. Ground truth only scores the test results. Each predictor uses 96 randomized regression trees with at least four training prefixes per leaf.

**Timing.** For an unresolved item let $p_q$ be its predicted probability of a pass on the available sensor at quality $q$. Estimate the value of waiting through $r$ future opportunities for this sensor by

$$
w_0=0.04,\qquad w_{r+1}=\frac{1}{3}\sum_{q=1}^3 \max(p_q,w_r).
$$

Request only when the current prediction exceeds the inherited price of 0.04 and reaches the wait value. Within a round, prioritize higher predictions. The probabilities are fitted. The price, recurrence, caps and six-round design were supplied. The recurrence treats future qualities as independent while the benchmark shuffles them without replacement. The controller makes local choices and has no guarantee of an optimal allocation across the queue.

## Limitations

This is persistent external memory for a frozen model. It identifies cases by supplied stable IDs and schedules new measurements. It cannot associate an unrelated event with an older case by semantic similarity. The test queue contains one discrete count, eight. The circular statistic exploits known geometry, and the benchmark uses matched events, clean references and a free quality gauge. No conclusion about natural video or real-world sensor drift follows from these numbers.

## Reproduce

Use Python 3.12 on CPU. In the standalone archive, NumPy alone suffices for tests, replay and verification. Run the following after extraction.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t .
python -m jepa.memory_play --db runs/my-memory.sqlite
python -m jepa.memory_verify
~~~

The verification command checks original prefix boundaries and the separately stored answer key, replays the six-round example and all 720 primary orders, checks summary arithmetic and regenerates two scenes from frozen weights. Use a fresh database name for a new run. The same path resumes a partially completed run.

From a repository checkout, create the active-study inputs first. Use a fresh output directory when rerunning the study so a completed database is never mistaken for a new queue.

~~~sh
python -m pip install numpy==2.3.5 scikit-learn==1.8.0
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m jepa.train --workers 3
python -m jepa.active_world --workers 3
python -m jepa.active_experiment --phase train
python -m jepa.memory_world --workers 3
python -m jepa.memory_train
python -m jepa.memory_play
python -m jepa.memory_bench
python -m jepa.memory_verify
~~~

Install Matplotlib and run `python -m jepa.memory_plot` to regenerate the chart. Small numerical differences may change near-threshold decisions on other platforms.
