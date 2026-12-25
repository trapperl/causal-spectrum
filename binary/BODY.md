# Pendulum lab · Watch, hear, predict and act

[Try the two-link version with variable camera blackouts and stereo impacts](AV.md) · [See how long it balances](../results/spectrum/av/report.md)

[Milestone 5 · Try the shared double-pendulum and lamp controller](BRIDGE.md) · [Cross-environment transfer results](../results/spectrum/bridge/report.md)

[Roadmap](../ROADMAP.md#capabilities-to-train) · [Trained checkpoint](../results/spectrum/body/model.json) · [Scores](../results/spectrum/body/scores.json) · [Training and evaluation](body_train.py)

**Can a sound help when vision disappears?** A simulated pendulum starts hanging down. A model sees a small image, picks a motor command and tries to balance the weight above the pivot. After a shove, its camera goes dark for ten frames. You can still see the real position in amber and the estimated one in mint.

## Try it

With Python 3.12 and NumPy 2.3.5, run from the repository root.

~~~sh
python binary/body_train.py --html Pendulum-Lab.html
~~~

Open the resulting file locally in a browser. Everything runs offline. No GPU, network or microphone access is needed. The generated HTML includes the [camera](body_camera.js), [controller](body_model.js), [caption predictor](body_words.js) and fitted parameters. The [page template](body_lab.html.in) needs the build step.

1. Wait for **Balanced**, then press a shove button. The camera disappears. Compare the amber weight with the mint ring. The lab reports the angular error at the tenth hidden frame.
2. Disable **Hearing**, restart and repeat the same shove. Hearing controls whether the model receives the knock. You can still hear it. Restart keeps the settings.
3. Use **Slow motion** to compare the incoming camera frame and generated images at 80 and 480 milliseconds ahead. Pause to read the caption. Turn off **Motor** to see the pendulum swing freely.

## What happened on new starts

We used 64 paired simulated starts with identical shoves in each condition. The motor had eight seconds to swing up. Then the rig received a random clockwise or counterclockwise shove and the model lost ten frames. The test continued for eight more seconds. A hold requires the angle to stay within 0.1 radians of upright and speed below 0.3 radians per second for 20 consecutive frames (1.6 seconds). The four-second column counts a completed hold by the deadline. The eight-second column requires a hold throughout the final 20 frames.

| Input during a shove | Held before shove | Mean angle error after 0.8 s | Held by 4 s | Held at 8 s |
|---|---:|---:|---:|---:|
| Stereo knock | 64/64 | 1.39° | 64/64 | 64/64 |
| No knock supplied | 64/64 | 83.04° | 25/64 | 64/64 |
| Left and right exchanged | 64/64 | 169.07° | 0/64 | 64/64 |
| Motor disabled, no knock supplied | 0/64 | 73.17° | 0/64 | 0/64 |

Hearing helped the model recover sooner. All three active conditions eventually recovered. The sound has a strong designed cue. A left or right impact has a fixed magnitude of 4.5 radians per second and one simulated microphone gets a louder signal. The model receives the waveform at the moment of impact. It does not have to discover when a sound happened, separate sources or infer an arbitrary force. The test says nothing about microphone recordings in a real room.

The earlier [two-link pendulum](LIVING.md) studied harder mechanics with angle and rate sensors. This single-link task tests whether different learned outputs can work together from pixels and stereo samples. The earlier [sound study](SENSES.md) tested memory for tones after a delay. Neither control result is directly comparable.

## Inside the checkpoint

The 79,573-byte JSON file contains specialized fitted components. Their shared state is a pose in 4,096 parts of a turn and a signed change per frame. The simulator knows the angle and speed. The live controller gets images, a timed waveform and its own predictions. The displayed score uses the simulator's state independently.

| Component | What was supplied | What was trained |
|---|---|---|
| [Camera and image generator](body_camera.py) | A fixed 48×48 view, a bright marker, a threshold and 512 angle-labelled images. | 64 image centroids and pixel prototypes. Interpolation maps image coordinates to pose and a predicted pose back to pixels. |
| [Motion](body_model.py) | 131,072 simulated transitions from random resets, with successive quantized pose labels and three possible actions. | A position-by-action table plus a speed correction fitted by alternating averages. The model predicts the change in angular displacement. |
| [Hearing](body_model.py) | 512 stereo examples with the rig initially upright at rest, a fixed energy comparison and observed displacements. | The signed correction associated with each microphone energy ordering. Centered or silent audio adds zero. |
| [Next byte](body_words.py) | Ten English descriptions in twelve pose and motion categories. Six bytes of history and two visual features. | Integer votes from the project's [shared learner](shared_tables.py). Each predicted byte is fed back until a period. There are 19 observed ASCII symbols. |

A supplied planner uses 120 rounds of discounted value iteration over 256 positions and 129 velocities. At each step it considers three actions, predicts the new pose and speed, and adds the cost of being away from upright, moving or using the motor to the interpolated future cost. The discount is 63/64. Each action is reconsidered when a new image arrives. During the blackout it feeds predictions back into the model. On the first visible frame it corrects position and keeps the predicted velocity until two real frames are available.

Python uses integer tables and costs. The [simulator](body_plant.py), image rendering and reporting use floating point. JavaScript uses Number. Tests check the rebuilt value grid and sampled decisions against Python. The checkpoint size excludes the planner's working memory and runtime. This work makes no end-to-end integer or transformer performance claim.

## Prediction checks and limits

On 2,048 separate random transitions the learned one-step image forecast had mean squared pixel error **11.12**, compared with **55.32** for carrying velocity forward through the same decoder and **713.21** for repeating the last frame. This averages over all grayscale pixels, including the dark background. The 480 ms preview is illustrative. The test scored one step.

The generator reproduced 2,047 of 2,048 reference captions exactly. Given the correct prefix it chose 63,792 of 63,793 bytes correctly. The same ten possible sentences occur in training. This checks whether the visual state drives the right caption. Open-ended language, natural photographs and arbitrary image generation remain on the [roadmap](../ROADMAP.md#capabilities-to-train).

The lab combines trained modules in one file. It has no common learned weights with the binary board planner. It does not keep learning as it plays. Training uses privileged pose labels, including the camera calibration. Learning a state directly from videos is a separate goal.

## Reproduce

~~~sh
python binary/body_train.py --train --score --html Pendulum-Lab.html
python -m unittest discover -s binary -p 'test_body*.py'
python -m unittest discover -s binary -p 'test_spectrum*.py'
~~~

The first command rewrites the fitted checkpoint and scores. The tests include deterministic retraining, feedback control, silence, exchanged microphones, held-out camera positions and caption decoding. Node enables JavaScript parity checks. The original development cases used seeds 50182 and 50183. They exposed a velocity error at camera return. The reported results use new seeds 67139 and 67140 after that fix. This is an engineering check on one simulated mechanism. It was not a preregistered benchmark.
