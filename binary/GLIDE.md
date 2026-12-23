# 012 · Visual Glider

Can a controller learn motion from a film of its own actions, notice a silent motor change and return to a target shown in a single picture?

[011](BRIDGE.md) learned discrete transitions from state-labelled examples and decoded lamps with a JEPA. Here each learner starts with 193 noisy grayscale frames and the 192 commands between them. There is no state decoder trained on labels, coordinate supervision, pretrained network, simulator access during fitting, or change notification. A separate evaluator owns the true path and scores every intervention.

## Use the model

The [standalone model](glide_model.py), [visual front end](glide_vision.py) and [planner](glide_plan.py) need only NumPy for CPU use. From the project root run Python with `PYTHONPATH=binary`. Images are finite grayscale intensities from zero to one. Keep the discovery and control camera registered.

~~~python
import json
import numpy as np
import glide_model as glide

# Supply a discovery video [time, 32, 32] and its integer commands [time-1].
def train(video, commands):
    fitted = glide.fit(np.asarray(video)[None], np.asarray(commands)[None])
    return json.dumps(glide.export(fitted), allow_nan=False)

# Supply two consecutive camera frames and a separate picture of the desired location.
def fly(saved_json, first_two, goal_picture, send_and_observe):
    pilot = glide.Pilot(glide.load(json.loads(saved_json)), first_two, goal_picture)
    for _ in range(32):
        command = pilot.choose()
        frame = send_and_observe(command)
        pilot.update(command, frame)
    return pilot.state["pos"][0]
~~~

Commands are 0 to coast or 1 through 4 to push along one of two opposing pairs. The controller knows the pairing, the sampling cadence and the wrapping image geometry. It learns how the pushes actually move this object. The [development export](glide-results/model.json) and the 4090 export describe different cameras and dynamics. A different scene needs a new fit. The model stores a learned background, template, noise statistics, selected family and velocity coefficients. It contains no discovery video, hidden position, motor setting, change time or random seed.

## What the learner does

### Vision from temporal variation

In a 32 × 32 periodic arena a smooth light moves among four stationary lights, textured scenery and sensor noise. Motion is continuous in both axes. The glider reappears at the opposite edge when it crosses a boundary. Each world has its own fixed background.

Estimate the background per pixel with a temporal median, estimate noise from the median absolute residual, and average aligned 7 × 7 residual patches around the moving peaks to learn a template. Only accept positive evidence exceeding both six noise units and 15% of the median training score. Use circular first moments of the denoised patch to estimate subpixel position. These are image-derived coordinates. The detector assumes the object moves enough to expose the background in most frames.

Measure the fraction of centers recovered to within half a pixel on new trajectories, both at full contrast and at 35%. Compare to the brightest patch in a single frame with local background subtraction. Report rejection when the glider disappears. In a separate stress test, translate only the scenery by five pixels without letting the detector recalibrate.

### Motion and hidden mechanisms

For position p, estimate velocity v by the shortest signed displacement since the previous frame. Fit two ridge regressions for next velocity with penalty 0.05. One uses a bias, both velocity components and the two commanded thrust components. The other adds a sine and cosine for each position coordinate. The simulator combines rotated inertia, a constant drift, unknown rotated thrust and, in half the worlds, a periodic current. Each world has one persistent combination. These families and the possible change type are engineering assumptions.

Use the first 143 of 191 transition triples for the initial fit and the last 48 for validation. Include the spatial terms only if they cut the validation sum of squared errors by more than 10%. Refit using all valid triples. Current presence is scored afterward. The learner has no access to the current's identity or coefficients.

For each world start 12 independent trajectories. Give the predictor just the first two observations and subsequent commands. Measure positions within one pixel at steps 1, 4, 8 and 16. Also score step 16 at 0.1 pixel. Compare fixed linear and fixed harmonic models, a fitted model without velocity history and straight coasting. Predicted speed components are bounded to ±6 pixels per frame, as in the simulator.

### Unexpected changes

At a hidden command index drawn uniformly from 12 through 23 of a 48-command random flight, rotate both motors by the same signed angle of 75–160 degrees. Repeat the same flight with no change and with only one opposing pair reversed. All arms share initial conditions, commands and sensor noise. The last case violates the shared-rotation assumption.

After subtracting predicted passive motion, use normalized dot and cross products to estimate how the observed thrust differs from its prediction. Require two agreeing surprises from valid visible triples before rotating both learned motor vectors. Coast commands and missing readings cannot trigger an update. Score usable responses within six and twelve presses, premature changes and stable false alarms. Measure predictions **before** each observation using the last 16 presses and a quarter-pixel tolerance. Compare to the identical frozen model. Report the one-axis reversal separately.

### Pursuing a visual goal

Each controller gets two starting frames and a goal image in the same scene. It receives a fresh frame after every command. Eight of the 32 post-command images omit the moving light, at zero-based indices 5–7, 19–21 and 26–27. During these gaps the controller propagates its own motion estimate. On reacquisition it applies half the position residual to predicted velocity until two consecutive observations are available. All policies in the same world receive identical target locations, occlusions and sensor noise, but generate separate trajectories.

At every step the planner evaluates all 625 length-four command sequences. It minimizes summed squared wrapped distances plus twice the terminal squared speed, then executes just the first command and replans. Costs use integer arithmetic at 1/256-pixel position and 1/4096 coefficient precision with ties to even. Greedy optimizes immediate distance only. The comparison changes both lookahead and terminal braking.

On stable flights compare the adaptive planner with greedy and a planner that holds its last reading and zeros velocity during gaps. On changed flights apply the same kind of rotation as above at a hidden index from 8 through 15. Compare adaptive planning with frozen planning and adaptive greedy. The hidden switch time is never passed to the controller.

Report the share of the final eight positions within one pixel of the goal, the same measure at half a pixel, the last position within one pixel, and the fraction of missing frames tracked within one pixel. All distances are Euclidean using the shortest wrapped displacement. A missing warmup or goal observation is counted as failure in control scores. Episodes have no early exit.

## Decisions and limitations

The [CPU development data](glide-results/pilot.json) use bases 1398100 and 1398200 with 64 worlds each. They motivated the tighter tolerance, camera shift and single-axis reversal stress tests after near-ceiling results at one pixel. These choices precede the independent 4090 run.

For each comparison use the within-block rate difference across 32 independent blocks. Require every gain in a claim to exceed two paired block standard errors. Below minus two is adverse. Keep smaller differences inconclusive. These are screening rules without a multiple-testing correction.

| Claim | Required comparisons |
| --- | --- |
| Video calibration helps localization | Fitted over raw at full and reduced contrast |
| Adaptive dynamics improve precision | At 16 steps within 0.1 pixel, adaptive over linear, harmonic and memoryless |
| The controller repairs a common motor rotation | Adaptive over frozen in the passive repair test and on changed flights at one pixel, with a stationary false-alarm rate below 5% |
| Motion prediction bridges gaps | Adaptive over stale during missing images on stable flights |
| Lookahead with braking improves fine control | Adaptive over greedy within half a pixel over the last eight steps on both stable and changed flights |

Always report the looser goal threshold, camera shift, false alarms, single-axis reversal and off-family failures too. The benchmark covers one bright object with known action pairing and periodic boundaries. It does not establish learning arbitrary latent physics, moving-camera perception, or transfer to natural video.

## Reproduce

Use the repository environment on Linux, Python 3.12, NumPy 2.3.5. For the CPU pipeline from the project root use a fresh directory.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_glide*.py' -v
python binary/glide_run.py --profile pilot --stage smoke --out runs/glide-pilot
python binary/glide_run.py --profile pilot --stage full --out runs/glide-pilot
python binary/glide_verify.py --summary runs/glide-pilot/summary.json --indices 0 1
~~~

The short pilot checks the runner. The two development blocks instead use `glide_experiment.block(base, 64)`, `blank`, `accumulate` and `summarize`. The [4090 request](../requests/012-visual-glider.md) fixes the final seeds, measurements and stopping criteria.

The GPU searches action sequences. Visual learning, system identification, rendering, filtering and evaluation use the CPU. Report fit, search, other control, forecast, and end-to-end times separately. Each smoke world checks one bank of synthetic fixed-point queries plus four four-step planners over 32 decisions, all 625 costs each. Compare every GPU value with NumPy exactly during smoke. The [reference digest](glide-results/cpu.json) specifically pins the independent fixed-point fixture. The full simulator uses floating point. Independent CPU replay checks fixture digests, every block's score totals and denominators, and the adjacent model digest. For replayed blocks the tolerance is one percentage point absolute per score, and for refitting the first model the maximum absolute float difference is 1e-5 with all discrete fields exact. Checkpoints, partial summaries and live status stay under the selected run directory.
