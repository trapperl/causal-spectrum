# 062 · Can short motor pulses reveal a hidden body?

[Estimator and evaluator](carry_hidden.py) · [Tests](test_carry_hidden.py) · [Runner](carry_experiment.py) · [Earlier first swings](SCALING-RESULTS.md) · [Separate timing diagnostic](CARRY-COST.md)

In 060 the learner knew each new body's lengths. Here it must estimate **both lengths, the tip mass and both friction coefficients** from four short responses. A second test asks whether these estimates predict a fifth movement. Several bodies could move similarly under a limited set of actions, so we score the two questions separately.

## What the learner sees

Each of 16 independent blocks contains a fresh library of 4,096 labeled training pendulums and 128 new unlabeled pendulums. All five properties are sampled independently and uniformly on continuous ranges. Library and target draws use separate random streams. The 2,048 targets come from the training distribution. This study tests interpolation.

| Quantity | Range | Maximum absolute error for a pass |
|---|---:|---:|
| Upper length, m | 0.260–0.540 | 0.042 |
| Lower length, m | 0.195–0.405 | 0.0315 |
| Tip mass, kg | 0.05–0.85 | 0.120 |
| Shoulder drag, N·m·s/rad | 0.10–0.46 | 0.054 |
| Elbow drag, N·m·s/rad | 0.04–0.16 | 0.018 |

Each pulse begins hanging at rest. There are 48 steps of 20 ms, giving 0.96 simulated seconds per pulse. The shoulder motor applies either +1.5 or −1.5 N·m for each of eight six-step intervals, four positive and four negative. The elbow is passive. The library records all 16 pulse programs. Targets receive only programs 0, 1, 2 and 3, in that order. Each starts from a reset, for a total of 3.84 simulated seconds excluding resets. Identical torque magnitudes and durations give equal integrated squared torque. Mechanical work can vary.

The sensors read shoulder angle, relative elbow angle and their rates. Independent Gaussian errors have standard deviations of 0.002 rad and 0.02 rad/s. The learner takes each fourth reading, starting at tick 4. The 12 samples in chronological order give 48 numbers per pulse. The library and targets have the same noise levels. Target noise is paired across methods by block, target and pulse.

## Learning and controls

For each program and each of its 48 coordinates, the estimator learns a median and standard deviation from library readings alone. It never receives the new body's properties or the simulator equations.

| Method | Inference |
|---|---|
| Binary | Set each bit when the reading is at or above the training median. Add Hamming distances across pulses. |
| Continuous | Subtract the same median, divide by the training standard deviation and add squared distances. |
| Shuffled | Use binary matching after randomly permuting the training labels once per block. |
| Prior | Use the five range midpoints, with no response information. |

The shared [ranker](batch_experiment.py) multiplies each response by 4,096, rounds to integers and sums squared differences on CUDA. Each bit mismatch therefore costs exactly 4,096 squared. For each target, the first three methods average the labels of the closest 16 library bodies, weighted by the reciprocal of one plus the accumulated integer cost. Ties prefer earlier library rows. Binary matching still uses numerical labels and weighted averaging for the final estimate.

The evaluator freezes predictions after the first pulse and after all four. Only then does it compare each estimate to the true properties. It also plugs each predicted body into the simulator and compares the resulting angular rates to the true body's rates on one reserved, nonperiodic 48-step torque program. That program has a different switching schedule and amplitudes and is absent from the library. Forecast success requires relative root mean square error at most 10% **in each rate channel** over the whole noiseless trace. This tests the usefulness of the inferred parameters under the supplied mechanics. It does not test independent discovery of the equations or a swing-up policy.

## Decisions fixed before scoring

1. **Joint identification.** After four pulses, require the binary estimator to pass all five absolute error limits together on at least 25% of targets, with supported gains over both shuffled labels and prior. Every threshold equals 15% of its property's full sampling interval. Also report all five individual scores.
2. **Prediction.** Require at least 50% binary forecast success with supported gains over both of those controls. Report partial results if either identification or prediction falls short. A good forecast alone leaves the body's identity unresolved.
3. **Cost of binarizing and value of more data.** Report binary minus continuous for each endpoint at both budgets. Separately report four minus one pulse for binary joint identification and forecast. A supported loss to continuous identifies information lost in this encoding. A supported gain from more pulses indicates useful additional evidence under this fixed sequence.

Use the mean of 16 within-block differences in success rates. Divide the sample standard deviation of the differences by four for a paired standard error. A gain exceeding two standard errors supports improvement, a loss exceeding two is adverse and other differences remain inconclusive. Treat the block as the independent unit because targets share a training library. These are exploratory criteria without a multiple-testing adjustment. Development used separate seeds in 15,010,000–15,019,999.

## Audit

Each target needs 32,768 library comparisons, shared with the shuffled control, plus 625 standard fixture comparisons. The 16-target smoke stage checks 534,288 integer costs. The study records 60 score columns and 44 paired comparisons. The exported example contains the seed to regenerate the library with `bank(base)`, learned medians and scales for the four programs, eight example targets and estimates, and per-target pass bits for every score. The full library stays reproducible from the code, pinned NumPy version and block seed.
