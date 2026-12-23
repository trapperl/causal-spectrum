# 014–018 · Learning on the clock

Experiment [013](DIAGNOSIS.md) gave every agent sixteen diagnostic commands and then reset the goal trial. Here motion never resets between tasks, the agent receives no event signal and every test pulse spends a real command. Which policy gets the glider to its targets while the world keeps changing?

Each study has a separate request, independent sample, smoke test, checkpoint series, report and saved controller. They can run in order without using results from a preceding run. The final comparison for 017 also checks the positive control in 016.

## Shared mission

Each world begins with the same [012](GLIDE.md) from-scratch discovery procedure. Fit vision and motion from 193 noisy 32 × 32 grayscale pictures and 192 random commands. Issue two starting images. The mission has 128 commands with four successive goal pictures, one every 32 commands, all captured from the original camera. Goal offsets are random signed jumps of 7–15 pixels on each axis. The controller receives only pixels and its own commands. The [evaluator](patrol_experiment.py) owns positions, velocities, regime identities and times. Each arm gets the same discovery data, warm-up, goals, event schedule and matched noise streams. Subsequent paths depend on its actions.

The 4090 search computes all 625 four-command plans on every step for every controller, even if a probe will override the first action. All learning is on CPU. Use the same terminal braking and fixed-point planner as 012. Cost means lost mission opportunities, measured in commands. Compute time is measured separately.

Each block contains 32 worlds with eight randomly placed stable controls and 24 changing worlds. All methods receive the same camera treatment within a study. The 018 scenario requires online optical registration on every frame. Other studies use the ordinary 012 detector. No controller receives event, visibility or recurrence labels.

## Five studies

| ID | Hidden pattern in changing worlds | Question |
| --- | --- | --- |
| 014 | A B C A | When does responding to prediction errors help? |
| 015 | A B C D E F | Under rapid changes, are dedicated probes worth their opportunity cost? |
| 016 | A B C B A B | Can the pilot recognize and reuse a learned regime? |
| 017 | A B C D E F | Can it reject near matches that repeat familiar controls with different physics? |
| 018 | A B C B A B plus visual shifts | Can memory still help with camera turns, appearance changes and missing frames? |

The [generator](patrol_scene.py) keeps the drift fixed. Interventions act before the designated command. Times below use zero-based command indices.

- **014** draws changes uniformly at 13–23, 47–59 and 84–95. B either reverses one motor pair or rotates both by a signed 55–105 degrees with independent gains 0.76–1.24. C retains B's controls and changes damping, turn and spatial current. A is the original discovery regime.
- **015** switches at 14–19 plus 19j for j from 0 to 4. Shuffle five nonzero 60-degree grid directions per world with ±8 degrees of jitter. Resample gains, damping, turn and current each time.
- **016–018** switch at 14–20 plus 21j. Use B as in 014. C reverses the other pair or rotates in the opposite direction and also changes passive dynamics. In all studies fresh passive dynamics have retention 0.33–0.55, signed turn 0.31–0.58 radians and four harmonic coefficients per output drawn from [−0.21, 0.21].
- **017** gives D, E and F the exact motors of B, A and C respectively. Multiply their inertia by 0.68, rotate it by a signed 0.25 radians and add independent perturbations in [−0.14, 0.14] to spatial coefficients, clipping to ±0.26.
- **018** links a quarter-turn and two translations to each changed regime. Dim the light to 22–48% gain and alter its width. The discovery camera returns with A. Drop the moving light once in each 16-command interval in changing worlds. The learner uses the [013 optical detector](diagnose_vision.py) frame by frame. Recall uses motion evidence alone. The stable controls have no dropouts.

## Decision rule inside the controller

The [online pilot](patrol_model.py) propagates through missing images. A valid velocity observation requires three consecutive detections. Motion surprises trigger an investigation after one error above 8s or two consecutive errors above 4.5s. Here s is 0.035 pixel ordinarily and 0.080 pixel for an inferred appearance change. Busy pilots cannot open another investigation. They start measuring from the next command after the alarm. No information about the new regime enters directly.

| Arm | Behavior |
| --- | --- |
| frozen | Keep the original motion fit and pursue the goal throughout |
| clock | Investigate for eight commands starting at indices 12, 44, 76 and 108, independent of evidence |
| full | Respond to a surprise with sixteen dedicated probes |
| passive | Respond to a surprise by fitting from sixteen ordinary goal-directed commands, with no dedicated probes |
| adaptive | Probe after a surprise and stop at a four-step checkpoint when the evidence is strong, up to sixteen commands |
| memory | Apply the adaptive rule and permit early recall from an episodic memory |

During a dedicated investigation, start with commands 1, 3, 1, 4 to excite both axes. Subsequent commands maximize the same two-step log-determinant and disagreement utility as 013. Fit the 16 grouped complex ridge regressions against the weights at the start of the window. Skip unusable triples and speed components at or above 5.93 pixels per step. At four-command intervals apply the best provisional fit given at least three valid samples. Bound the inertia spectral norm at 0.96, motor entries at ±1.9 and spatial coefficients at ±0.42 to limit extrapolation. Adaptive stopping requires evidence from both axes, four valid samples, and a penalized score margin above two over the best alternative with a different high-level motion diagnosis. If a spatial change is selected require at least eleven valid samples. The 16-command cap applies regardless of quality. A later surprise can interrupt the next pursuit, never the current investigation.

The [memory](patrol_memory.py) protects the discovery model and keeps three other completed fits in a circular queue. Skip saves whose maximum coefficient difference from a stored model is at most 0.02. At four-command checkpoints, compare predictions made by the starting model and each stored fit on the current valid transitions. Require at least three observations covering both motor axes. The candidate must have RMS error at most 2.75s, peak error at most 5.25s and a summed squared error advantage of at least 12s² over every competitor. A successful lookup immediately ends the investigation. No hidden regime IDs enter this test.

## Scores

- **occupancy** counts every position within one pixel of the current goal, including probe steps. **changed** and **stable** split by world. **fine** uses half a pixel. **reached** counts targets reached at least once in their 32 commands and **finish** scores the final step for each target.
- **early** and **late** score occupancy at offsets 0–5 and 8–13 from each switch. **last_three** uses offsets 0–13 from the last three switches. This is exactly the three returns in 016 and 018 and the three near matches in 017.
- **free** is the share of steps without a dedicated probe in changing worlds. **last_free** restricts that measure to the last three windows. **forecast** is the fraction of pre-observation next-position predictions within 0.25 pixel, **tracking** is post-observation accuracy within one pixel, both in changing worlds. **sampled** measures tracking on the eight actual dropouts in 018. Elsewhere it samples every sixteenth observation as a visible control.
- **alarm4** counts switches with a new investigation alarm in offsets 0–3. **stable_alarm** counts stable worlds with any such alarm. Clock and frozen have no alarm mechanism.
- **bank** counts 14-step event windows with at least one retrieval, correct retrieval, correct learned non-A retrieval or incorrect retrieval. The evaluator labels each memory by the physical regime at the time its fit completed. An identification score does not by itself establish fit quality. The last three windows are also scored separately. **ever_wrong** and **ever_learned** include the entire changing-world flight. A window may contain both a correct and a wrong retrieval.

## Criteria fixed before the final runs

Use 16 independent block differences, matched by world. Require the mean gain to exceed twice the paired standard error. Below minus twice the SE is adverse. Otherwise call the comparison inconclusive. For a multi-part question, report each part even when a joint claim fails. Absolute thresholds use pooled rates. These are screening rules without a multiple-comparison correction.

| ID | Required evidence |
| --- | --- |
| 014 | Adaptive beats clock and frozen on changed occupancy and has at most 5% stable alarms. Report the passive comparison separately. |
| 015 | Adaptive beats full on both changed occupancy and free time. Separately, dedicated probes earn their cost only if adaptive beats passive on changed occupancy. Report prediction quality too. |
| 016 | Memory beats adaptive on last_three and last_free. Require at least 50% last_correct and 50% ever_learned. Check the whole-flight comparison to passive too. |
| 017 | At most 5% last_wrong, at most 10% ever_wrong and the memory minus adaptive changed-occupancy gain minus two SE above −3 percentage points. Require the 016 recall thresholds as a positive control before claiming discrimination. |
| 018 | Memory beats adaptive on changed occupancy and last_three, beats frozen on forecast, and tracks at least 70% of hidden frames within one pixel. Report passive and the wrong-retrieval rate. |

The [development pilot](patrol-results/pilot.json) uses two blocks of four per study. Additional exploratory blocks of eight used 1598100 through 1598500 in steps of 100. They suggested ordinary pursuit could outperform costly exploration and prompted keeping passive as a first-class baseline. No final seed informed the choices. Only a small, engineered set of repeated physics is represented. These studies do not measure real video, continuous time, open-ended structure discovery or a learned decision policy.

## Run and verify

Use the repository environment and a fresh folder under runs. The study flag selects one scenario. From the project root in Bash run

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_patrol*.py' -v
study=014
out=runs/patrol-demo-$study
python binary/patrol_run.py --study "$study" --profile pilot --stage smoke --out "$out"
python binary/patrol_run.py --study "$study" --profile pilot --stage full --out "$out"
python binary/patrol_verify.py --summary "$out/summary.json" --indices 0 1
~~~

The CUDA profile requires a reviewed revision, a separate smoke clearance and the GPU lock. Main base = (study number + 2) × 100000, block stride 100. Pilot starts at main minus 500. Timing uses main minus 600 on CPU and main minus 100 on the 4090. The common smoke reference uses 1599800. Discovery streams come from 012. Patrol streams use [12900, base, part] with parts 1000–1006 and 1100 plus step. The [runner](patrol_run.py) saves atomic per-block checkpoints and limits each job to 90 minutes from smoke. The [verifier](patrol_verify.py) recomputes all totals and paired statistics. The fixed-point fixture and all denominators must match exactly. Allow one percentage point per score per block for independent floating-point replay and 1e-5 absolute error per saved float. Discrete fields must match exactly.

## Standalone and host use

The saved model comes from the memory arm in the first changing world of block zero. It contains the detector, current motion weights and saved motion memory. It starts a new mission from a fresh warm-up pair and drops incomplete diagnostic windows. No world labels, goals, seeds or flight images are embedded. Supply original-camera goal pictures, two consecutive starting frames and subsequent camera readings with intensities in [0,1]. Use PYTHONPATH=binary.

~~~python
import json
from patrol_model import Pilot

def start(path, warmup, goal):
    with open(path) as f:
        return Pilot(json.load(f), warmup, goal)

def step(pilot, send):
    command, probing = pilot.choose()
    image = send(command)
    feedback = pilot.update(command, image)
    return command, probing, feedback
~~~

A host can call pilot.set_goal with a new goal image, use the returned alarm and recall signals, and save pilot.export() as JSON for another mission in the same scene.
