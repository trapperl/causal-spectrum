# 145 · Which details must the model remember?

A successful route can hide a poor world model. [The self-play route](../results/hangar-selfplay/report.md) completed 490 of 500 games without sensing. In [144](../results/144-hangar/report.md), predictions recognized trouble but few corrections helped. We now evaluate action effects, sensor prediction, control and retention separately. Hangar is one application.

## The reusable part

[Consequences](consequence145.py) takes a history of observation bytes, an action ID and future bytes. The interface contains no game, position, seed or simulator. Any action without examples is rejected. The two adapters supply different observations and intervention durations. They use the same learner with separate fitted memories. This tests reuse of a learning rule. Cross-domain transfer of learned parameters remains open.

| Layer | Hangar | Cart |
| --- | --- | --- |
| Observation | Three recent camera and stereo summaries | Three measured centroids and two sound peaks |
| Intervention | Keep the current controls or apply a practiced correction | Coast or apply one of two opposing pulses |
| Future | Next camera and sound summary, availability and two exit events | Four future positions |
| Decision | Prefer a supported exit advantage, with a bounded landmark vote | Choose a predicted stable landing, then minimize position error and speed |
| Stress test | Harder starts and a return to the original skill | Weaken the motor after training without revealing the change |

## The math that changes memory

For history h, action a and outcome y, store the counts n(h,a,y). Write N(h,a) for their sum over y. Two histories can share a table only if both contain at least two observations for every trained action and, for every a and y,

~~~text
n(h,a,y) × N(g,a) = n(g,a,y) × N(h,a).
~~~

This is the weighted version of [contextual equivalence](../docs/context.md). Divide each action histogram by its greatest common divisor to obtain its canonical integer form. Retain the multiplicity and the original history at every lookup point. Sharing an outcome table therefore preserves the empirical distribution and the distances used in retrieval. New contradictory observations can split the class through `updated`. Matching finite counts cannot certify an unseen action, sensor change or future environment.

For an exact match, use its own observations. Otherwise use the nearest min(15, floor(sqrt(n))) samples for that action by byte L1 distance, including all ties. Weight by original counts and round each prediction once. Similarity here is an approximation. Keep its errors separate from those of exact table sharing. Bytes widen to signed 16 bits before subtraction. Weighted sums use signed 64 bits with each total bounded by 256 times the larger of sample count and input width, both strictly below 2^55. Larger integer operations use Python integers.

## Three tests worth carrying forward

1. **Predict the effect of an action.** In [Hangar](doom/HANGAR145.md) run both alternatives on matching pre-action observations. Compare the predicted change in the next 40 sensory bytes with the actual signed difference. Predicting zero change is a strong control. Also report each stream’s absolute errors, exit probability errors, no-history forecasts, separate image-only fits and misaligned sound. A good average prediction can still miss what an action changes.
2. **Use the same rule outside games.** In the [integer cart](transfer145.py), train on 1,024 distinct physical starts, each with all three actions. Test on 384 disjoint starts. A noisy camera observes motion before a strike. Stereo peaks carry evidence of its direction and size. Give the controller no hidden state. After a pulse, coast for four readings. Success requires final displacement at most ten and speed at most four. Test the frozen choices with motor strength reduced from six to four, then verify forecasts and decisions after reload. These are synthetic sensor summaries. The hidden change tests robustness without teaching adaptation to a new motor.
3. **Separate lossy representation from exact sharing.** [The resolution comparison](abstraction145.py) buckets inputs at widths 1, 4, 8 and 16. For each, predict either four positions or only the success flag per action. Measure unique input histories, distinct empirical tables and held-out success at both strengths. Bucketing can erase needed detail. Goal labels can erase effects that matter for other goals. The number of shared tables is not a byte count. Every distance anchor remains stored. All settings are reported without selecting one on test scores.

Run the two non-game checks from the root with the existing NumPy environment.

~~~sh
python3 -m binary.transfer145
python3 -c 'from binary.abstraction145 import compare; print(compare())'
~~~

## Recorded evidence

[Worker report](../results/145-hangar/report.md) · [Per-start numbers and integer error totals](../results/145-hangar/summary.json)

* The cart stabilized 254 of 384 starts with both sensors, 82 with the camera, 178 with stereo and 108 with mismatched audio. Only 268 starts had a successful command available. With a weaker motor the frozen multisensory policy achieved 229 of 384. The causal structure of this simulator deliberately makes the two streams complementary.
* In Hangar, the mean absolute error of predicted action differences on 272 pairs with two observable next samples was 7.67 byte units, compared with 10.06 using only action and checkpoint and 13.69 predicting no change. Image-only error was 7.59. This offers no clear evidence that sound improved that prediction. Of 311 paired examples, 39 did not have two live next samples and were excluded from the action-difference calculation.
* The policy changed course in 440 of 500 harder games. Relative to the unchanged champion it gained 45 wins and lost 72. Allowing a second correction cost seven net wins against the single-correction variant. Five nonzero map votes changed zero decisions. Thus this run provides no evidence of a navigation benefit from the graph. On return to skill 1 it finished 91 of 100 versus 97 for the champion. These outcomes argue against promoting this controller.
* Full-resolution fits shared zero empirical tables in both domains. Exact repetition was scarce. At cart bucket width eight there were 354 input histories and 353 trajectory tables versus 176 goal-only tables. The trajectory model stabilized 240 versus 235 starts, and 207 versus 202 with the weaker motor. That difference compares target representations. It does not measure a loss from exact sharing, which preserves the empirical counts.

### What to measure next

Keep a fixed set of observed action trials. Compare a trajectory predictor with a bank of success predictors under an explicit byte budget that counts lookup keys, outcome tables and multiplicities. For each new target, give the planner only the requested position and tolerance. Score first-attempt control before any new observations, then charge for every additional observation used to improve. Measure the original target again. A conditional goal predictor that sees target coordinates at training and test time is a stronger control than a table for a single goal. Report both.

## Research decision

Preserve the reusable predictor and the task-specific baselines. Promote an architectural change only with held-out evidence for its stated capability. For example, a lower sensor error supports forecasting, and a positive matched win difference supports control in that environment. Require a direct comparison against a single-stream fit before attributing gains to a second modality. Interpret the map-disabled control as removal of its vote at deployment, with practice held fixed.

The next architecture test should vary the **goal** while keeping physical dynamics and recorded interventions fixed. Freeze one predictive memory. Give it a new target at decision time, then compare it with retrained success tables at a fixed example and storage budget. Check the old target after learning a new one. That test would distinguish reuse of dynamics from remembering how to win one task. It should precede another round of route tuning.
