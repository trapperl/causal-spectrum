# Double pendulum with integer learning and no derivative estimates

**Result.** The new controller held 256 of 256 starts through a 400 ms camera blackout with stereo on the original panel and another 256 of 256 on a second panel. The earlier controller also held all 256 original starts. At 600 ms the new one held 153 of 256 on the original panel, down from 164 for the previous integer controller. The simulation makes a sound at impact. Muting it during the 400 ms test cost all holds. Continuous vision with sound muted held all 256.

**Which mathematics contributed?** Separating questions learn acoustic comparisons. Matched motor interventions distinguish passive movement from the extra response to each command. Exact [contextual equivalence](../../../docs/context.md) shares complete joint response rows. A separate test uses a tentative common effect to decide which measurements to skip. It reduces calibration work at a cost in accuracy. Human-supplied trajectory search, quadratic scores, camera markers and feedback timing remain important.

[Scores and counts](report.json) · [Motion memory](../../../binary/link_direct.py) · [Planner](../../../binary/link_direct_score.py) · [Camera](../../../binary/link_direct_eye.py) · [Ear](../../../binary/link_spectrum_ear.py) · [Evaluator](../../../binary/link_direct_run.py) · [Earlier integer method](../repair-links/report.md) · [Original floating-point method](../av/report.md)

## What changed in the motor controller

The [old implementation](../../../binary/link_spectrum.py) subtracted responses to opposite pulses and divided by the pulse spacing to form a motion Jacobian. This version does not call that code. The controller receives integer measurements, learns from them, chooses a command and predicts the next state using integer operations. There is no numerical differentiation, gradient optimization or backpropagation. The **external** historical apparatus still uses floating point for simulation, jitter, instrument rounding, rendering, sound generation and evaluation. No physical robot was used.

1. **Find a swing.** The supplied [integer sequence search](../../../binary/link_spectrum.py) starts at rest and mutates button sequences. It tests the entire trajectory, then tries single-command substitutions. Seed 471, 56 batches of 1,536 sequences, 18 batches of 1,025 alternatives and 128 ticks per sequence give 13,371,648 simulated transitions. The runner measured the winning 128-step trajectory again. It did not load a trained controller.
2. **Rank the actions.** Around each of 129 reference states, observe all 41 legal commands at 81 matched resets. Position offsets are −512, 0 or 512 ticks. Velocity offsets are −128, 0 or 128 ticks per frame. The external reset instrument returns four integer coordinates at 1,024 subunits per tick. All 10,449 full high-resolution response rows were distinct. This step consumed 428,409 measurements and saved no rows through equivalence.
3. **Value a continuation.** For each future cost table, sum measured costs against orthogonal columns on the reset grid. The state columns are constant, individual coordinates, centered squares and pair products. The action columns are constant, the command and its centered square. Retain total degree two, using integer products and rounded integer quotients. At the swing endpoint, center the outcome for the degree-two terms to separate endpoint bias. The supplied running penalties are 4, 2, 64 and 32 on squared state errors and 300,000 on squared command deviations. There are 120 extra upright planning steps. At execution the learner evaluates all 41 legal options and takes the lowest score.
4. **Predict after acting.** At each reference, vary each of four input coordinates across 1,025 settings and record both joints' velocity changes for every command. Keep the passive outcome for each setting. Subtract it from each of the 41 outcomes and store one shared row only when **all** joint contrasts are identical within that reference. A separate equality check restores every measured outcome. For simultaneous deviations, assume the four categorical effects add after correcting for repeated centers. Lookup rounds to the nearest measured position in range and clips beyond the range. This approximation is tested separately below.

## A significant planning limitation

The internal cost calculation explores hypothetical command values on an integer lattice with 65,536 subunits per motor step. It allows extrapolation beyond the actuator range. Of 20,088 internal decisions, 19,887 used fractional motor steps and 1,386 went outside the physical menu. The peak magnitude was 5,028,827 subunits versus a physical limit of 1,310,720. **Every command measured on the bench and every command sent to the motor was legal.** The hypothetical values are part of the supplied planning approximation.

On 32 development starts with seed 83921, clipping hypothetical commands to the physical range led to 5,427 nonpositive quadratic terms and zero successful swings. The relaxed planner held 32. This makes the relaxation material to the result. Earlier exploratory scalar-cost fits also failed, including an overflow during fitting. These are development results with design choices informed by failures. No claim of a generally valid bounded planner follows.

## What the controller actually sensed

- Simulated 64 × 64 RGB at 50 frames per second, with the original colored markers and a supplied contrast threshold. The full camera uses nearest measured marker vectors from 16,384 labelled frames. There is no tangent or slope fit. A 512-frame nearest-only control held 4/256. A separate version fills in 15,872 synthetic entries per link by repeated integer midpoints around the ordered calibration cycle. That version assumes smooth cyclic motion and uses 512 actual frames.
- The [existing integer ear](../../../binary/link_spectrum_ear.py) learns from 4,096 paired impact and quiet resets plus 4,096 background packets. It selects questions by separating measured directions. Equivalent questions may vote together. No live impact flag or position is passed through sound. The earlier representative-only check found no command changes attributable to pooling those acoustic questions.
- The observer retains the previous requested torque and predicts motion from it. There is no independent measurement of delivered torque. A control that still acted but always forecast as if the motor were off reached the blackout on all 256 starts and held zero. Replaying the swing without feedback reached the blackout on zero starts.

## Paired results

Each entry is a count of successful holds out of 256 simulated starts. The [original judge](../../../binary/av_check.py) ends a trial for excess speed, excess tilt after swing-up or a late failure to settle. The same starts, image jitter, sound noise, push times and strengths are regenerated for paired conditions. The extra panel uses a separate seed on the same mechanism.

| View and motion memory | Original 400 ms | Original 600 ms | Second 400 ms | Second 600 ms |
|---|---:|---:|---:|---:|
| Full measurements | 256 | 153 | 256 | 152 |
| 512 frames plus midpoints | 256 | 146 | — | — |
| Fewer motor measurements | 256 | 149 | — | — |
| Both reductions together | 256 | 152 | 256 | 146 |
| Previous integer method with numerical slopes | 256 | 164 | — | — |
| Original floating-point method | 256 | 168 | — | — |

Original seed 84271601. Second seed 29830011. With continuous video, full stereo and muted each held 256. During the 400 ms gap the full model held zero with sound muted, zero with channels reversed and zero with a matching knock but no push. This last failure exposes a misleading sound cue. The reduced versions were explored after the initial comparison. Trials at different settings reuse starts and must not be added as independent observations.

## What sharing saved

**Exact, measured equality.** Of 528,900 forecast contexts there were 528,278 different raw rows across the per-reference tables. Removing the passive part and retaining it separately left 260,268 distinct command-contrast rows, eliminating 268,632 repetitions including 387 repeated center settings. Array payload fell from 90,970,800 bytes for unshared contrast rows plus passive outcomes to 47,972,952 bytes including indices. This compares identical integer widths and excludes Python object overhead. Exact substitution preserves measured answers. It does not explain a gain in holds.

**A provisional rule for acquiring fewer measurements.** Query all 41 commands at nine anchor positions along each coordinate. For each command and receiver, ask whether the observed contrast intervals have a common intersection within one tick of rounding uncertainty. If every question passes, retain the measured anchors and only measure passive movement in the interior. Predict the command effects there from the center. If any question fails, measure the complete menu. This extends the measured equality idea to a falsifiable approximation. It is not an exact equivalence theorem.

On all 129 references the second coordinate needed the full menu. The other three passed the anchor test. The reduced memory received 5,957,220 forecast measurements versus 21,684,900 in the full version. It was fit before the withheld answers were gathered. Of 15,727,680 withheld responses, 6,972,416 matched both coordinates exactly. No coordinate missed by more than one tick. The sparse version changed 39,226 jointly live commands at 400 ms on the original panel. Both held all starts. At 600 ms it lost four holds.

The 72.5% saving applies only to forecast calibration. Counting search, the path replay, action-score measurements and forecast measurements gives 35,485,085 transitions for the full method and 19,757,405 for the reduced one, before audiovisual calibration and evaluation. Both exceed the earlier integer controller's training budget. The full and reduced variants share the swing and action-score data in this run.

**A harder test of the additive assumption.** Vary all coordinates jointly on 64 resets per reference and score every command, seed 8112. Across 338,496 joint transitions, full lookup was exact on 2,153. Its sum of absolute velocity errors was 14,358,073 ticks over 676,992 coordinates, with worst error 566 ticks per frame. The reduced lookup had 2,209 exact and a maximum error of 564. The one-tick observation applies only to the single-coordinate survey, not to general motion.

## Reproduce

Python 3.12 and NumPy 2.3.5, from the repository root. The default uses one process. The recorded run used four Linux fork workers after training. The output includes all seeds, calibration counts, saved swing commands, separate held-out measurements and comparison failures.

~~~sh
PYTHONPATH=binary OPENBLAS_NUM_THREADS=1 python3 -B -m unittest binary.test_link_direct binary.test_link_direct_score binary.test_link_direct_eye binary.test_link_spectrum binary.test_link_spectrum_ear binary.test_effect_rows
OPENBLAS_NUM_THREADS=1 python3 -B binary/link_direct_run.py --workers 4
~~~

The older interactive blackout demo, changing-mechanism monitor and lamp-transfer studies retain their original methods. This report covers only the new two-link balance controller.
