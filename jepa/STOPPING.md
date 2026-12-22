# When should a JEPA look again?

**The system recovered the right number of groups in all 180 evenly spaced trials with 1.50 views per event.** Always taking four views gave the same result at 2.67 times the observation cost. The system also withheld a count in all 60 trials with continuous variation. Two premature decisions on uneven groups show where the rule needs work.

[Protocol](STOP_PROTOCOL.md) · [Calibration](results/stop-calibration.json) · [Results](results/stopping.json) · [All 360 trials](results/stop-panels.json) · [Exploratory comparisons](results/stop-comparison.json) · [Reproduce](#reproduce)

![Three recorded decisions. At low noise the score passes on the first observation, at high noise it passes on the fourth, and for continuous changes it stays below threshold.](results/observation-decisions.png)

For the middle example, the system proposed **3, 3, then 8** groups. It rejected the first two proposals because the evidence was weak. On the fourth view the score reached 0.45, clearing the learned cutoff of 0.4300. All three examples use teacher seed 11 and display 0.

The [two-sensor follow-up](ACTIVE.md) lets the system change perspective or stop spending its budget while a count remains unresolved.

## What did it learn?

We supplied the [shared-context mathematics](../docs/context.md), a frozen JEPA encoder, and a schedule for checking the evidence. The system learned **one stopping threshold** from the repeatability of its own groupings. The encoder weights stayed fixed.

Each trial starts with a batch of 512 different events. Another view means a fresh noisy measurement of the same response for each event. The simulator supplies the correspondence between repeats and a clean reference frame. At 1, 2, 4 or 8 total views per event, the [estimator](COUNTS.md) averages hidden feature changes and proposes between 1 and 16 groups. The [decision rule](stop_policy.py) asks two questions.

1. Does the spectrum support this count? The score is the drop from eigenvalue k to eigenvalue k + 1 in the normalized shared-context kernel.
2. Is even the weakest group distinct? Compare each group's 90th percentile radius to the distance to its nearest neighboring center. Take one minus the largest ratio, floored at zero. A group with fewer than five members or coincident centers fails the check.

The smaller score must reach the threshold. A proposal of one group gives zero evidence for forming multiple groups. At the first passing score the count is locked. If all four checks fail, the system leaves the count open. It cannot affirm that there is exactly one group.

[Calibration](stop_calibrate.py) used 2, 5 and 7 outcomes plus continuous changes. For each proposal, a separate set of eight noisy views of the same events supplied a repeatability target. The counts had to agree at two or more and memberships had to agree at an adjusted Rand index of at least 0.90. Of 240 proposals, 124 passed this test. We weighted the false-positive rate twice as heavily as the false-negative rate when fitting the cutoff. The score measures evidence on a scale from zero to one. It has no probability interpretation.

The 3-, 4- and 8-outcome tests used new scenes, visual patterns and noise. The stopping rule saw no ground truth, noise level or future views. The simulation continued after each decision so every comparison could use the same observations. Costs count requested noisy views, excluding the shared reference frame, calibration and computation. We measured observation savings. Runtime savings remain untested.

## When did the extra views help?

The main test used equally likely, evenly spaced outcomes. The harder test varied the spacing and made the most common outcome four times as likely as the rarest. Fixed schedules always reported a count in the table below.

| Schedule | Evenly spaced, correct / 180 | Wrong | Unresolved | Uneven, correct / 120 | Wrong | Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| 1 view | 156 | 24 | 0 | 53 | 67 | 0 |
| 2 views | 160 | 20 | 0 | 87 | 33 | 0 |
| 4 views | 180 | 0 | 0 | 106 | 14 | 0 |
| 8 views | 180 | 0 | 0 | 115 | 5 | 0 |
| **Adaptive** | **180** | **0** | **0** | **117** | **2** | **1** |

Adaptive observation used **1.50 views** on average for evenly spaced groups and **3.05** for uneven groups. On the evenly spaced trials, it stopped 154 times after one view, 6 after two, 14 after four and 6 after eight. All 24 errors that a single view would have made were among the 26 cases it chose to revisit.

| Equally likely outcomes | Mean views at noise 0.10 | At 0.25 | At 0.50 |
|---|---:|---:|---:|
| 3 | 1.00 | 1.00 | 1.10 |
| 4 | 1.00 | 1.00 | 1.10 |
| 8 | 1.00 | 1.10 | 5.20 |

Noise is the per-pixel Gaussian standard deviation. Each cell contains 20 trials from four displays and five trained encoders. At the highest noise with eight outcomes, one view failed 20/20 times. Four views got all 20 right. The adaptive rule still asked for eight views in six of these cases. The savings came from stopping early on easier trials.

**Uneven failures.** Both errors came from teacher 11, display 3 with eight outcomes. At noise 0.25 it accepted seven after one view. Four views would have corrected it. At 0.50 it accepted seven after four views. The eight-view proposal was still seven but fell below threshold. The unresolved trial had three uneven outcomes at noise 0.50. Its successive proposals were 13, 14, 3 and 13.

**Continuous control.** The rule spent all eight views and abstained in every trial. This demonstrates restraint but does not establish that a signal is continuous. A fixed one-view check with the same threshold also abstained on all 60. The system has no way yet to decide that more measurements will be futile.

## Did the eigenvalues matter?

We [replayed](stop_compare.py) the recorded proposals after the primary experiment. These comparisons are exploratory. Each variant calibrated its own cutoff on the original calibration data. All variants retained the same spectral count estimator.

| Stopping signal | Cutoff | Evenly spaced, correct / mean views | Uneven, correct / wrong / unresolved | Uneven mean views |
|---|---:|---:|---:|---:|
| Minimum of both scores | 0.4300 | 180 / 1.50 | 117 / 2 / 1 | 3.05 |
| Eigenvalue gap alone | 0.4300 | 180 / 1.50 | 117 / 2 / 1 | 3.05 |
| Separation alone | 0.5367 | 180 / 1.74 | 117 / 0 / 3 | 3.08 |

The eigenvalue gap alone reproduced every stopping time and answer. The local check added no measurable benefit at the combined cutoff. Using separation alone with its own higher cutoff traded two wrong answers for two additional abstentions. All three variants abstained on all continuous trials. Testing separate cutoffs on fresh episodes would help establish whether this tradeoff persists.

As a check on the value of choosing *which* trials to revisit, we computed the expected score from randomly reassigning the same view budgets within each family and forcing a count. This gives 158.8 correct out of 180 evenly spaced trials and 83.2 out of 120 uneven trials. These are exact expectations before rounding, calculated from each fixed schedule's success rate.

## Can it revisit just one ambiguous event?

After the count was accepted, we tested 512 new events per trial on separate layouts. A [fixed geometric rule](stop_events.py) accepts a new event when it lies within one third of the distance from the winning center to its nearest neighbor. Otherwise the system reobserves that event up to eight views. Labels map each center to its majority training class for scoring only. The costs below exclude learning the groups.

| Evenly spaced, 92,160 events | Correct | Wrong | Unresolved | Correct / all | Mean views |
|---|---:|---:|---:|---:|---:|
| 1 view | 89,647 | 2,513 | 0 | 97.27% | 1.00 |
| Adaptive | 91,368 | 445 | 347 | 99.14% | 1.34 |
| 4 views | 92,028 | 132 | 0 | 99.86% | 4.00 |
| 8 views | 92,157 | 3 | 0 | >99.99% | 8.00 |

At eight outcomes and noise 0.50, adaptive assignment got 9,476 of 10,240 right (92.54%) at 2.99 views, with 419 errors and 345 unresolved. Four fixed views reached 98.72%. Counting the groups correctly can coexist with uncertainty about individual members.

On the 119 uneven trials with accepted counts, adaptive assignment got 59,849 of 60,928 right (98.23%) with 470 wrong and 609 unresolved at 1.62 views. One view reached 95.67% and four reached 99.60%.

These synthetic response patterns lie on a circle in a two-dimensional signal space. Noise levels reuse the underlying events and scaled noise draws within a scene. Displays share encoders. Counts of trials describe this benchmark and should not be read as independent estimates of performance on natural video, correlated noise or changing events.

## Reproduce

Run from the repository root with Python 3.12 on CPU. The standalone archive includes the five baseline checkpoints and the saved experiment under `runs/stopping`. With that archive, skip training, calibration and the experiment to audit the saved results directly.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t .
python -m jepa.train --workers 3
python -m jepa.stop_calibrate --workers 3
python -m jepa.stop_experiment --workers 3
python -m jepa.stop_verify
python -m jepa.stop_compare
~~~

The verifier checks the calibration, first passing decisions, view accounting and all summaries, then reruns all 18 conditions for one teacher and display. The comparison script uses the published records under `jepa/results`. To generate the chart from a run, install Matplotlib and run `python -m jepa.stop_plot`. Floating-point results may differ slightly across platforms.
