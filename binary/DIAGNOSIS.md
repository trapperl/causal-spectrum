# 013 · Which part of the world changed?

[Visual Glider](GLIDE.md) lost the object when the scenery moved and could only repair a shared motor rotation. Here a world model can revise its view of the camera, the object, either motor pair, inertia and spatial currents. Does it know what to leave alone? Do experiments chosen for information give it better predictions than equally many random or balanced commands?

## The trial

Each learner starts from scratch with a noisy 193-frame movie and the 192 commands between frames. It fits the [012 detector and dynamics](glide_model.py). Only images and commands cross the boundary to the learner. The evaluator keeps all generation parameters, true locations, event times and scores. Each model belongs to one world.

In a monitoring flight of 20 random presses following two warm-up observations, a single unannounced event occurs on press 5 through 13. The full factorial design includes every subset of these five changes twice per 64-world block. World order is randomized.

| Component | Intervention |
| --- | --- |
| Camera | Rotate by 0 to 3 quarter turns, then translate both axes by 3 to 29 pixels on the 32-pixel torus |
| Appearance | Reduce gain to 22–48% and change the width from 1.12 pixels to 0.72–0.90 or 1.45–1.95 |
| Motors | Reverse one opposing pair, or rotate the two pairs differently and scale their strengths by 0.68 or 1.32 |
| Inertia | Replace damping with a factor of 0.27–0.50 and turn by 0.34–0.68 radians in either direction |
| Current | Replace four sine/cosine coefficients per output, each uniform on [−0.26, 0.26] |

For each set containing a motor event, one world has a single reversal and the other a change to both pairs. The starting camera and dynamics use the 012 distribution. Exactly 64 final worlds have no intervention and 32 have only an isolated reversal. Do not generalize from those small subsets alone.

The monitoring score uses the first visible sign of a different pose or appearance, or a motion error above 0.19 pixel on a valid observed triple. We count alarms within four presses, premature alarms and alarms in stable worlds. All agents have a **scheduled** 16-command diagnostic window after monitoring, even without an alarm. The schedule guarantees the intervention has occurred if there was one. The alarm does not start the probes. The monitor supplies the last estimated pose and a vote for appearance change on at least three of the last four images. The final two images initialize the probes.

## How the model works

### Separating optical changes

[Vision](diagnose_vision.py) correlates the scene with the learned background using FFTs over 4 rotations × 32 × 32 periodic translations. After alignment, a Gaussian fit on a wrapped 7 × 7 residual patch estimates gain, width and position using four damped Gauss–Newton steps. Relative amplitude outside 0.73–1.37 or relative width outside 0.8–1.25 suggests an appearance change. The original centroid is retained for an unchanged object. The object must be a single bright, roughly Gaussian source and the camera needs an asymmetric background.

Measure localization on 16 new frames per world. Score changed camera cases at half a pixel against the frozen decoder. Score changed appearance cases at 0.05 pixel against the fixed decoder with the same estimated camera correction.

**Separate ambiguity test.** The 012 scenery stress moved the background alone. From two original-view starting pictures, predict the next position under the old model and an issued random command. Apply the new dynamics to the actual next step. At original brightness either shift the whole image or the background alone by five pixels right. Repeat at one pixel up. For a pure estimated translation, compare the registered position with the position after restoring its offset. Pick whichever is closer to the motion prediction, breaking ties in favor of registration. A detected rotation falls back to registration. Score at half a pixel. Compare against registration alone and the frozen decoder. This is a separate one-step test, never used as input to the other trials.

### Competing motion explanations

The [investigator](diagnose_model.py) represents each observed velocity innovation as a complex number, with horizontal displacement as the real part. Its seven complex features are two signed commands, the preceding complex velocity and four spatial harmonics. Multiplication by a complex coefficient can change both damping and rotation. We keep the original constant drift. Four groups may change independently, giving 16 subsets. Selection uses only valid consecutive observations, excluding speeds within 0.07 pixel of the physical cap.

For each subset form a feature matrix Z with columns scaled by prior widths (1.25 per motor, 0.35 for velocity, 0.23 per harmonic). Disable columns outside the subset. Let y be measured velocity minus the original model's unclipped prediction. With noise scale s = 0.035 for standard images and 0.080 for changed appearance, solve

~~~text
A = Z* Z + s² I
b = Z* y
u = solve(A, b)
score = log det(A / s²) − real(b* u) / s²
~~~

Here * denotes conjugate transpose. The score drops a term common to all subsets. The smallest score wins. Map the coefficients back to physical units and add only the selected corrections to the discovery fit. This is a regularized evidence criterion. Measurement errors can be correlated, so the score margin is not a calibrated probability. Refit from the original model after each probe. Compare all five predicted flags with truth after 4, 8 and 16 commands. Also score identification of the two motor axes separately.

### Choosing probes

All three policies start at the same state with matched noise streams and observe the results of their own actions.

- **Active** evaluates all 25 two-command sequences. Predict the intermediate position and velocity with the current best model. For each two-row scaled design D, compute log det(I + D C D*), where C is the inverse full-model A. Add log(1 + V / 0.04) for the variance V of first-step predictions across the 16 fits, weighted by exp(−0.25 × score) after centering. Execute only the first action of the best pair and reconsider after observing it.
- **Random** samples uniformly from coast and the four pushes.
- **Balanced** uses the fixed sequence 1 3 2 4 1 1 3 3 2 2 4 4 3 1 4 2. Every direction occurs four times.

Three additional controls use the active data. **Reset** allows all four motion groups to update, retaining the same prior and visual calibration. **Frozen** keeps the entire discovery model. **Legacy** applies the 012 shared motor rotation rule during the active probes with the original visual decoder. All six models hold their parameters fixed for subsequent evaluation.

### Independent predictions and goals

For each world start eight new trajectories. Show two frames from the changed view, then give only commands for 16 steps. Measure positions within one pixel at steps 1, 8 and 16 and within 0.25 pixel at step 8. Score absent warm-up estimates as failures. Include the isolated motor reversal, all reversals, current changes, motor-only changes and unchanged worlds separately.

The goal test resets to another fresh common start. Show the target in an original-view photograph. Controllers observe new images after every command, evaluate the same 625 four-step sequences with the 012 cost, execute one command and replan. They have 32 presses. Report the share of the last eight positions within one and half a pixel and the final position within one pixel. The flight scores include no cost for the preceding 16 probes. There is no privileged state or target coordinate input.

## Decisions before the 4090 run

The [CPU pilot](diagnose-results/pilot.json) uses bases 1499500 and 1499600 with 32 worlds each. An earlier development trial at 1498100 showed that naming the changes was easier than predicting the new motion. A pilot of registration alone also failed on moving scenery. That motivated the continuity comparison and smaller translation stress. All decisions below precede final data.

| Question | Required evidence |
| --- | --- |
| Does vision recover? | Active over frozen on camera localization and over fixed on appearance localization |
| Can motion distinguish the two five-pixel shifts? | Continuity over frozen on both and over registration on scenery, with at least 95% on each. Report one-pixel stresses separately |
| Can the model name simultaneous changes and preserve intact components? | At least 90% exact five-flag matches on mixed cases, at least 90% detection and preservation for each component, at most 5% stable alarms |
| Are active probes worth using? | Active over both random and balanced on forecast8. Separately require both gains on exact16 to claim better diagnosis or both gains on goal to claim better control |
| Does selective revision help? | Active over reset on forecast8 and precise8 |
| Does it repair the 012 failure and reach goals? | Active over both legacy and frozen on reversal8 and goal. Report solo_flip8, mixed_goal and stable_goal too |

For every required gain use paired block differences across 32 independent blocks. Require a positive mean exceeding twice its standard error. A mean below minus two standard errors is adverse. Smaller differences are inconclusive. Absolute thresholds use aggregate rates. These are screening criteria without multiplicity correction. Report failed comparisons, high rates achieved by simpler methods and any losses. Results concern a known family of mechanisms, one scheduled diagnostic interval and synthetic images. They do not establish open-ended discovery of arbitrary physics.

## Reproduce or reuse

Use the existing Python 3.12 and NumPy 2.3.5 environment. From the project root, in a fresh output folder, run

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_diagnose*.py' -v
python binary/diagnose_run.py --profile pilot --stage smoke --out runs/diagnose-pilot
python binary/diagnose_run.py --profile pilot --stage full --out runs/diagnose-pilot
python binary/diagnose_verify.py --summary runs/diagnose-pilot/summary.json --indices 0 1
~~~

For a standalone controller or a host model with a camera and action interface, set PYTHONPATH=binary. Use float intensities in [0,1], shape (32,32), and action IDs 0 through 4. A batch of one suffices. An external policy can supply its own diagnostic commands.

~~~python
import json
import numpy as np
import glide_model as glider
import diagnose_model as diagnosis

def calibrate(discovery, actions, watch, commands, send):
    old = glider.fit(np.asarray(discovery)[None], np.asarray(actions)[None])
    images = np.asarray(watch)[None]  # two starting frames plus one per command
    cal = diagnosis.monitor(old, images, np.asarray(commands)[None])
    agent = diagnosis.Investigator(old, cal, images[:, -2:])
    for _ in range(16):
        a = agent.choose()
        agent.update(a, np.asarray(send(int(a[0])))[None, None])
    return agent.guess()[0], json.dumps(diagnosis.export(agent.repaired()))

def fly(saved, first_two, original_goal_image, send):
    pilot = diagnosis.Pilot(diagnosis.load(json.loads(saved)), first_two, original_goal_image)
    for _ in range(32):
        action = pilot.choose()
        pilot.update(action, send(action))
    return pilot.state["pos"][0]
~~~

The saved model belongs to the first world without selection. It contains the learned detector, revised coefficients, estimated pose and appearance switch. It contains no generator labels, images of the flight or random seed. The CPU performs learning, registration and diagnosis. CUDA accelerates goal search only. The [runner](diagnose_run.py) checkpoints each block and the [verifier](diagnose_verify.py) checks totals, all paired comparisons, fixture digests and the saved model. For the full study, use the [4090 request](../requests/013-diagnosis.md).
