# When can the controller trust its ears?

[Play Listening Lab](../../../binary/LISTEN.md) · [Roadmap](../../../ROADMAP.md) · [Protocol frozen before scoring](https://github.com/trapperl/causal-spectrum/blob/a3dfed0ab6de0ef02476bc8a15445a537b34a6c5/binary/LISTEN-PROTOCOL.md) · [Scores](scores.json) · [Trained calibrations](model.json) · [Recorded sensor packets and poses](replay.json)

**The double pendulum held through 183 of 192 real shoves and 191 of 192 fake knocks from a separate speaker.** With the camera off, the controller could use differences between the two microphone signals that it had previously associated with visible motion. Playing the exact microphone recording without touching the rig still fooled it. Only three of those 192 trials finished upright.

**The original skill survived, but choosing it required evidence.** Carrying over the most recent calibration gave 42 holds on the 256 original starts. After 12 visible examples per session, the controller recognized the original setup in all 24 sessions. It recovered 256/256 holds with no refitting and reproduced the [original blackout summary](../av/report.md), including every stop tick, peak tilt and dark-frame error percentiles.

## The same starts under four controllers

Each entry in the first three columns counts completed holds out of 192. A missed shove means no sound correction on a real impact. A false alarm means a correction on a separate speaker knock. A reaction can be in the wrong direction or have the wrong magnitude.

| Controller | Real shove | Speaker only | Exact recording only | Missed shoves | False alarms |
|---|---:|---:|---:|---:|---:|
| Adaptive ear | 183 | 191 | 3 | 1 | 2 |
| Frozen ear | 40 | 44 | 2 | 0 | 169 |
| Muted | 0 | 192 | 192 | 192 | 0 |
| Continuous noisy joint sensors | 192 | 192 | 192 | — | — |

On **183/192 matched starts**, the adaptive controller held both the real shove and the speaker decoy. The frozen ear did so on seven. The two controllers shared the same motion calibration, gain, noise, starts and interventions. Neither reacted to background noise. Muting sound was sufficient for the no-contact conditions but lost every real shove. The direct controller received always-available joint readings, including velocities, and represents a different information budget.

The primary test counted real and speaker holds per setup. Adaptive won 23 setups, tied on one and lost none. With the setup as the independent unit, the two-sided exact sign probability was 0.0000002384. The adaptive controller exceeded both 90% hold targets and preserved the 256 original holds after visible practice. The matched exact-copy challenge was excluded from that comparison in advance.

## What went wrong

- **An unfamiliar setup passed the familiarity check.** In setup 11 (zero-based index 10), the .925 kg tip and relocated microphones produced an original-model error of .129 rad/s across the first 12 practice pairs, inside the .15 threshold. The learner kept its original motion and sound models. That one setup accounted for eight of nine failed real holds, both speaker false alarms and the one lost speaker hold. The remaining real failure was a missed sound on another heavy rig. All failed holds exceeded the tilt limit.
- **A perfect replay removed the evidence of contact.** On 191/192 exact copies the adaptive ear applied the same correction it used on a real shove. In each matched pair the evaluator checked identical predicted states and motor commands until the camera returned or either trial stopped. The controller cannot tell the pair apart during this interval. Balancing after a copy does not establish that it recognized the deception.
- **Keeping a skill and selecting it are separate problems.** Only 42/256 original holds survived without visible recalibration. We tested a protected original plus one replaceable local calibration per session. This does not establish spontaneous recognition at an arbitrary switch time or retention of every new setup.

## What was trained and tested

We generated 24 independent simulated setups. Both microphone positions and their ordering varied, the .45 kg tip was replaced by a lighter or heavier one, and a decoy speaker occupied a different position from the two strikers. Each setup received 96 matched practice clips with RGB and stereo. The two branches of a clip share a reset and a command. The learner uses the observed displacement difference to decide whether a sound predicts motion. It uses quiet motion to fit the [previously trained payload responses](../identify/report.md). The original model was recognized on one changed setup. The other 23 learned local calibrations.

The simulator supplied no payload value, microphone location, impact time or contact label to the learner. Each trial began with the ordinary swing. The practiced load took effect during the upright hold at a known handoff. The camera lost 20 frames at 50 Hz. The knock arrived within the first five dark frames. Both absolute link tilts had to stay within .35 rad while holding and within .08 rad during the final second. See the [full protocol](../../../binary/LISTEN-PROTOCOL.md) for velocity limits and timing.

A real shove and a separate speaker decoy share the emission waveform and noise. The speaker differs in its physical location. The audio simulation uses simple distance attenuation and propagation delay, with no reverberation. It also supplies known resonant bands and paired practice resets. This tests a particular synthetic setting. Real rooms, arbitrary sounds, unsupervised continuous adaptation and combined motor faults remain open.

## Cost and preservation checks

[Reproduce on CPU](../../../binary/LISTEN.md#reproduce-the-study) · [Controller](../../../binary/listen_model.py) · [Simulation](../../../binary/listen_world.py) · [Evaluation](../../../binary/listen_check.py)

One CPU thread with Python 3.12.16 and NumPy 2.3.5 took 1.295 process seconds to generate practice data, train and save the 24 sessions, then 32.347 seconds for scoring and export. There were 2,304 changed-rig episodes and 512 return episodes, with paired reuse of starts. The serialized archive is 163,786 bytes. A fitted local calibration used a median 7,112 bytes of JSON. That excludes the protected checkpoints and runtime arrays. The acoustic and control calculations use floating point.

Separate regression runs reproduced the earlier 128 gravity reversals and 128 high-friction cases for both the diagnostic and previous controllers. The two-machine replay reproduced all 260 motor commands and 64 lamp presses after switching and restarting. These are checks on the earlier controllers. The 256 original blackout returns above test the new listening controller directly.

The [roadmap](../../../ROADMAP.md) keeps the first-start replay, the false recognition and exact copies as regression cases. Another pendulum variant would tell us less about generalization than applying the same learn, predict and act cycle to a different task.
