# Learning the effect of stereo packets on a two-link rig

**The shared [empirical equivalence rule](effect_rows.py) determined which acoustic questions could vote together.** On 192 new paired events, sharing changed four strike predictions. The ear reduced error relative to silence and ignored the corresponding speaker on 182 pairs, compared with 179 using one question per decision. Neither method could both react usefully to a strike and ignore an identical copy.

[Integer ear](link_spectrum_ear.py) · [Simulation and scoring](link_spectrum_listen.py) · [Report](../results/spectrum/repair-listen/report.json) · [Tests](test_link_spectrum_ear.py)

## What the learner receives

Each observation is 160 signed 8-bit samples per channel. Paired simulated resets supply the same initial state and motor action, then either quiet or a sound. An instrument measures the difference between the resulting angular positions in integer ticks. One turn is 1,048,576 ticks. The two outputs describe the shoulder and the elbow **relative** to the shoulder over one 20 ms window. No source names, strike timing, mass, microphone positions or frequencies are supplied to the learner.

This diagnostic uses quantized position instruments during calibration. It does not estimate those labels from camera pixels. The external [Listening Lab generator](listen_world.py) supplies the acoustics, including two resonances. The [simulated impulse](identify_check.py) and [mechanics](pend_discover.py) supply the paired trajectories. They use floating point. The learner uses integer products, comparisons, scale factors, counts, integer square roots and integer division throughout.

## What is learned, and what is supplied

- Quiet recordings set a noise floor and a rejection threshold midway between the lowest-energy measured effect and the largest observed energy below it. A quiet recording can be rejected before any lag calculation. This assumes separation in energy at the bottom of the range.
- The supplied vocabulary has 98 questions. They measure channel energy contrast, simultaneous channel agreement, and three agreements at each lag from 1 to 32 samples. No particular frequency or lag is selected in advance. Products are normalized by total packet energy in units of 1/65,536.
- A supplied direction code rounds each measured displacement in units of one quarter of its largest absolute coordinate. Zero denotes no effect. For each candidate cut of a question, the learner compares ordered disagreements in the two groups. For group size $n$ with counts $n_i$, the contribution is $(n^2-\sum_i n_i^2)/n$. Integer cross products compare these sums.
- Only the best tied cuts enter the [weighted substitution test](../docs/context.md). For each of their two answers the learner compares the full empirical distribution of measured direction codes after removing common integer factors. Answers are aligned on the first calibration example. The first best cut supplies the reference. Equally calibrated cuts vote together. A tie uses the reference. Each split requires a measured nonzero distribution contrast. The two answer rows are observational questions. The physical intervention is the matched quiet-versus-sound pair.
- Equal conditional distributions do not prove equal decisions on new samples. The empirical voting step is a hypothesis, tested by replacing each vote with its representative at prediction time while retaining the same learned branches and leaf values. The 4,214 probe merges in the report are summed across fits and splits, including unselected classes. They are not a count of changed decisions.
- Depth is capped at six. Leaves with unresolved direction conflicts abstain by predicting zero. Resolved leaves use a supplied proportional law, learning the ratio of summed displacement to summed packet amplitude from matched trials. Amplitude is the integer square root of energy above the learned noise floor. With at most 16,384 examples, packet energy at most 5,242,880 and target magnitude at most one turn per axis, the scaled displacement product stays below 40 trillion. The final split comparisons use Python integers.

## What changed in the diagnostic

Seed 720415 generates 24 independent rig layouts with changed payload, microphone arrangement and a separate speaker. Each has 96 practice packets balanced between strikes and speaker events, plus 96 quiet packets. Eight fresh paired events per layout use the same site, polarity, strength and carrier for real and speaker packets. The frozen comparison uses 1,024 original fixed-rig strikes and 1,024 quiet packets. No layout adaptation is applied to it.

| Condition | Strike improves on silence | Ignores speaker | Both in the same pair | Both with an identical copy |
|---|---:|---:|---:|---:|
| Frozen on original rig | 98 | 0 | 0 | 0 |
| One question per decision, after adaptation | 182 | 188 | 179 | 0 |
| Equivalent probes voting, after adaptation | 184 | 188 | 182 | 0 |

Improvement means lower total absolute error across the two coordinates than predicting zero. Ignoring a sound means predicting exactly zero on both axes. The identical copy is the same packet assigned a zero-effect counterfactual. A deterministic predictor with that input alone cannot distinguish the causes. The 192 trials share 24 calibrations. These descriptive results are sensor tests. The earlier [balance study](LISTEN.md) measured a different endpoint.

From the repository root, run the diagnostic and its unit tests with Python 3.12 and NumPy.

~~~sh
python3 -B binary/link_spectrum_listen.py
python3 -B -m unittest discover -s binary -p test_link_spectrum_ear.py
~~~
