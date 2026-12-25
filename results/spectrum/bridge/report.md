# Milestone 5 · Transferring control experience

[Try it locally](../../../binary/BRIDGE.md) · [Initial protocol](protocol.md) · [Follow-up protocol](adapt/protocol.md) · [Shared checkpoint](adapt/model.json)

**An experience on one machine can fill a gap in the other machine's training.** On a fault pattern previously seen only on the opposite machine, the adaptive model settled 148 of 512 double-pendulum trials and solved 14,468 of 16,384 light puzzles. Repeating local practice for the same 512 commands reached 6 and 13,229. The advantage goes away when a single machine provides all four patterns.

## Follow-up · one adaptive controller

The first study failed when the timing changed. We [froze a follow-up](https://github.com/trapperl/causal-spectrum/commit/862c5da3b9e225fc5b84c30c0a5acdc16f2e104e) before scoring new blocks. Give each controller four histories of 128 commands. **Shared** has two from each machine. **Repeated local** practices the two locally available patterns twice each. **All local** and **All other** get all four patterns on one machine. **Pooled** merges the exact shared evidence into one table. The first four methods use the same likelihood update. The scorer never tells any controller which pattern is active.

| Double pendulum, settled out of 512 | Shared | Repeated local | All local | All other | Pooled |
|---|---:|---:|---:|---:|---:|
| Pattern taught by the other machine | **148** | 6 | 174 | 151 | 23 |
| Pattern taught locally | 177 | **184** | 173 | 162 | 56 |
| Switch halfway from local to other | **101** | 26 | 100 | 95 | 41 |
| No faults | 508 | 508 | 508 | 508 | 508 |

| Two-press lamp goals out of 16,384 | Shared | Repeated local | All local | All other | Pooled |
|---|---:|---:|---:|---:|---:|
| Pattern taught by the other machine | 14,468 | 13,229 | 14,474 | 14,476 | 14,216 |
| Pattern taught locally | 14,410 | 14,567 | 14,421 | 14,509 | 14,123 |
| Switch halfway from local to other | 14,059 | 13,601 | 14,034 | 14,094 | 14,117 |
| No faults | 16,204 | 16,205 | 16,202 | 16,204 | 16,163 |

On the other machine's pattern, shared practice rescued 142 swings and lost none relative to repeated local practice. On lights it improved 452 sessions and hurt 17, adding 1,239 goals. Both gains were positive in all 16 blocks. When the fault changed halfway, the shared controller gained 75 settled swings and 458 goals. On familiar faults it **lost seven swings and 157 goals**. Sharing can displace useful local practice. The two-link machine still fell in most faulty trials.

Each condition has 16 training blocks with 32 sessions per block. The 32 lamp puzzles in a session share a history. We used four designed patterns, one simulated physical mechanism, fresh goal and disturbance streams, and a fresh lamp circuit per block. The gains describe these settings. They do not establish a general advantage for mixed training. See the [paired results](adapt/scores.json) and [session counts](adapt/sessions.json).

## First study · does the timing itself transfer?

The [original test](https://github.com/trapperl/causal-spectrum/commit/50057cfbe1a8073423912beaba22139673b557b7) gave both machines the same kind of fault with independent timings. The main control shuffled the order of the exact same training observations. All rows use locally calibrated dynamics. The columns for changed timing use the next pattern in a fixed cycle with no new practice.

| Fault practice | Matched rig | Matched lamps | Changed rig | Changed lamps |
|---|---:|---:|---:|---:|
| Other machine, 128 | 174 | 14,615 | 0 | 12,548 |
| Same evidence shuffled | 9 | 13,121 | 9 | 13,087 |
| Other machine's overall reversal rate | 12 | 13,527 | 11 | 13,533 |
| Repeat last clear result | 20 | 12,830 | 9 | 12,838 |
| Assume normal | 11 | 13,395 | 13 | 13,428 |
| Same machine, 128 | 175 | 14,619 | 0 | 12,534 |
| Pool both, 256 | 168 | 14,618 | 0 | 12,511 |
| Same machine, 256 | 174 | 14,649 | 0 | 12,521 |
| Given the current fault | 505 | 16,074 | 505 | 16,071 |

On matched timing, preserving order added 165 settled swings and 1,494 goals. Relative to shuffling, reversal Brier loss fell from 0.118 to 0.036 on motor probes and from 0.120 to 0.045 on lamp probes. The predictor learned useful timing. Simply pooling practice lost seven swings and one goal versus 128 local samples. Doubling the quiet gap between bursts raised pooled successes to 328 and 15,116. With no faults it reached 503 and 15,895. See [full scores](scores.json), [sessions](sessions.json) and the [initial checkpoint](model.json).

## What counts as success

The double pendulum starts pointing down. A shoulder motor chooses among 41 torque commands every 20 ms. The elbow is free. A perturbation at 1.6 seconds tests recovery. Both links must remain within 0.35 radians of upright throughout the two-second hold after a 3.2-second launch, within 0.08 for the last second, without exceeding the rate limit. The lamp learner must match all four target bits after exactly two presses at a switch setting held out of calibration. Each selected goal is reachable and needs two presses.

We used 2,048 training and 256 selection probes for the rig and 128 measurements per button to learn the lamp circuit. The clean fits are separate. The shared computation predicts the reliability of commands from recent forecast errors and selects actions by expected loss. Faults reverse motor torque or swap paired buttons. The common fault vocabulary, separate practice sessions, candidate pairings and loss functions are supplied. A command is the time unit for the shared patterns. Real electronics, shared perception and independent discovery of physics remain open.

## Reproduce on CPU

Use Python 3.12 and NumPy 2.3.5. Use new paths for results. The follow-up reads the saved first rig model so the mechanism stays fixed. Node enables the offline JavaScript checks.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/bridge_train.py out/primary
python binary/bridge_transfer.py out/adapt
python binary/bridge_replay.py
python binary/bridge_build.py Two-Worlds.html
python -m unittest discover -s binary -p 'test_bridge*.py'
~~~

The primary run used [52.0 process seconds](timing.json) including the 1.17-second physical fit, with a process peak of 33.7 MiB. The [follow-up](adapt/timing.json) used 76.1 process seconds including comparison controls. Those totals include whole batches and all comparison policies. Saved checkpoints occupy 50,329 and 58,305 bytes including comparison counts. The browser also holds both simulators and the 32 paired sessions. No GPU was used. The history counts, probabilities and comparisons use integers in Python. Physical fitting and control still use floating point. The [32-step transformer comparison](../duel/report.md) remains separate.
