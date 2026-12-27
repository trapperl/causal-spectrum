# 139 · Learn from the original Doom E1M1 map

**Next studies** · [140 · Follow a demonstrated exit](HANGAR140.md) · [141 · Learn from practice](HANGAR141.md) · [142 · Build and replay a mental map](HANGAR142.md) · [143 · Decide when to change course](HANGAR143.md) · [144 · Correct the champion route](HANGAR144.md) · [145 · Predict consequences and correct twice](HANGAR145.md). The adapter now steps each tic individually to match the human recorder. Add `--legacy-skip` to reproduce the original four-tic batch behavior.

[Roadmap](../../ROADMAP.md) · [Training loop](experiment.py) · [Integer policy](model.py) · [Sensor encoder](features.py) · [Tree](tree.py) · [Game adapter](engine.py)

**First experiment.** Can one CPU model learn how the view and stereo sound change after a button press, choose buttons from those forecasts and reproduce its decisions from a recording? The game is Hangar, the first map of the original Doom campaign, running in ViZDoom's ZDoom-based engine. Skill 1 is the starting point. Keep E1M2 unseen for a later transfer study.

A clean level exit is the gameplay goal. This first pilot tests the pipeline, with a limited number of decisions. An episode cut short for the pilot is never an exit. The game supplies no score for intermediate progress. No campaign win has been established by software tests.

The [original recorder notes](RECORDER.md) describe the earlier equipment checks on Doom shareware 1.9. A forced level change verified the scoring signal there. It was never a learned win. Both the [original recorder](record.py) and its tests remain available.

## Set up locally

Use Python 3.12, NumPy 2.3.5, [ViZDoom 1.3.3](https://vizdoom.farama.org/release_notes/) and [OpenAL Soft](https://vizdoom.farama.org/introduction/python_quickstart/). On Ubuntu or WSL the OpenAL runtime package is `libopenal1`. A graphics window is optional for automated play. A GPU is unnecessary. Run all commands from the repository root.

Supply your own unmodified Doom 1 IWAD. Put it at `runs/doom/doom.wad` or set `DOOM_WAD` or the earlier `DOOM_IWAD` to the absolute local path. The worker pilot additionally matches the original recorder’s fingerprints for shareware Doom 1.9, registered Doom 1.9 or The Ultimate Doom 1.9. If using a separate worktree, point that environment variable at the original file before starting the worker. No asset download, new map or conversion is needed. Keep the game, private paths, raw recordings, traces and learned checkpoints off GitHub.

Use a dedicated environment if the existing one should remain untouched.

~~~sh
uv venv --python 3.12 .venv-hangar
uv pip install --python .venv-hangar/bin/python -r binary/doom/requirements.txt
source .venv-hangar/bin/activate
export HANGAR_PYTHON="$PWD/.venv-hangar/bin/python"
python -m unittest discover -s binary/doom -t .
python -m binary.doom smoke
~~~

The WAD check rejects common wrong games, missing maps and damaged directory entries. It checks E1M2 and E1M8 markers for identification only. It does not read those maps into the learner or certify every edited copy. The local manifest records the IWAD digest and the game version. The stock [original levels configuration](https://github.com/Farama-Foundation/ViZDoom/blob/1.3.3/scenarios/doom.cfg) is used with an explicit IWAD, E1M1, HUD, sound effects, no music, no automap buffer, no extra game variables and no scenario overlay. Do not leave a local `_vizdoom.cfg` in the working directory.

Two tests in the earlier recorder require the game package, and one of those also needs `DOOM_IWAD`. The pilot launcher sets that variable, requires every test to run and stops if one fails. Smoke runs the same 32-decision sequence twice. It requires motion, changing audio, two active channels, correct controls and a four-tic clock. If audio is silent, check OpenAL Soft. Recording the sound buffer can mute live speaker output. The repeatability flag covers the exact RGB and PCM bytes. If it fails, do not assume that replayed starts are identical.

## Run the short pilot

The repository worker uses [pilot.sh](pilot.sh) on a clean checkout of the code commit named in the run request. If that run is queued, let it own `runs/139-hangar`. To run separately on your own, choose another directory.

~~~sh
python -m binary.doom train --out runs/hangar-local
python -m binary.doom play --model runs/hangar-local/model.json --visible --commentary --seed 14500001
python -m binary.doom audit runs/doom/play/model-14500001.av.gz --model runs/hangar-local/model.json
~~~

The default checkpoint for `play` and `audit` is `runs/139-hangar/model.json`. The visible player allows up to 5,250 decisions, about ten minutes of simulated game time. Speech is not required. `--commentary` prints a goal, an observed sound cue when present, the chosen action and supporting motion counts. These deterministic captions only summarize the recorded decision. Actions are reproducible without displaying captions. Avoid attributing a choice to sound on the basis of loudness alone.

**Frozen pilot settings**

| Role | Seeds and limits |
|---|---|
| Preflight | 13901000 twice |
| Online training | From 13901001, fresh seed per episode, 4,096 decisions total, at most 1,024 per episode |
| Forecast validation | 14001000, up to 512 decisions from the exploration policy |
| Frozen play | 14101000 and 14101001, up to 512 decisions per policy and seed |
| Later confirmation | Keep seeds 14900000–14900019 unused |

The default run uses no human recordings. At startup the player explores with forward movement, turns, strafes, fire and use. After each completed training recording it refits the tree and view graph on accumulated examples, atomically saves a checkpoint and reloads it. Practice mixes forecast-based choices with short exploratory sequences. Live evaluation freezes the learner and resets episode memory. Each run has four evaluation conditions.

- **Model** uses the learned forecasts and view graph.
- **Probe** uses only scripted exploration and stalled-motion recovery.
- **Imitate** uses the most frequent action in the reached leaf. On the default run it imitates the collected controller, with no expert supervision.
- **Muted** uses the same frozen checkpoint and no current or past sound features. This tests sensitivity to missing sound. A separate `train --mute` run fits a matched model without audio inputs.

Expect at most 8,704 stored decision packets on this pilot. Budget 3 GiB free for local output. Timing, disk use and throughput depend on the host. The worker has a 25-minute outer limit and the training loop checks an inner 20-minute deadline. No GPU job is scheduled.

## Inputs, learning and memory

Every four tics the model receives 320 × 240 RGB, 2,520 preceding signed stereo sample pairs at 22,050 Hz and the previous buttons. The record keeps sensor bytes separate at a common game tic. The RGB grid samples the upper 192 lines. Health and ammo on the bottom HUD are recorded but not parsed by this grid. Neither internal game coordinates nor object labels, map data, seed, score or future observations enter the policy.

- The encoder produces 40 visual, 12 audio and 12 control and memory trits. Missing PCM differs from observed silence. Grid features are hand-specified. The optional flat byte control samples fixed offsets and adjacent-byte differences, without learning a row stride.
- The integer tree learns frequencies of actions and three binary outcomes. In order, these are next sampled motion, next audio level increase, and a new view or exit within eight decisions. Motion is a sum of at least four across the ten binned motion features. New views are coarse visual signatures. Different rooms can collide and turns can look like progress. A future observation is a label only. Absent terminal images and unsupported actions do not become negative examples.
- Splits use integer count purity and up to 28 feature pairs from an eight-feature shortlist. The optional `--merge` shares leaves with matching normalized joint counts and matching observed varying-feature contexts. Pure leaves may share immediately. This conservative test differs from the tolerant [Connect Four method](../../results/spectrum/equiv/report.md). Keep unmerged trees as the default.
- Fast scoring combines predicted motion and novelty with fixed action preferences. Slower memory retains event order, repeated visits and stalled movements. For each view and first button choice the learner counts whether the view after 8 and 24 decisions was unseen at choice time or the episode had succeeded. It favors a chosen move briefly and can interrupt it. These are conditional estimates under recorded continuations. No independent high-level neural policy is fitted.
- The action graph records actual changes between view signatures. A real exit is the only way to introduce a terminal success node. Reverse traversal supplies route lengths when that evidence exists. With no successful path the learner explores using its forecasts. Alias errors, loops and wasted shots remain possible. The recovery policy is supplied and counted separately.

The sensor and tree arithmetic uses widened integers. The largest audio reduction fits in signed 32 bits. The tree caps samples at 2²³, scales squared counts by 4,096 and keeps that numerator within 2⁵⁸. Planning uses Python integers. Engine physics, the external +1 reward, machine timing, presentation pacing and reporting are outside the learner. No gradient updates or pretrained weights are used.

## Read and reproduce the result

`config.json` pins local configuration, source digests and package versions. `summary.json` is updated at recording boundaries. `model.json` holds a reloadable tree, view graph, delayed counts and training file digests. Each private `.av.gz` contains a header followed by timed action and status labels, uncompressed RGB bytes and little-endian stereo bytes inside a gzip stream. Each adjacent `.av.jsonl` describes the scored alternatives before each action and the outcome afterward. No raw episode is part of the public results.

The validation table compares the predicted next button with repeating the last button. It reports the number of supported recorded actions. The three arrays of prediction hits use only matched rows where the real and shuffled buttons differ and both are supported. Divide by `matched_different_action`, leaving a zero denominator unscored. A tie or loss against shuffled buttons is a failure to demonstrate useful action conditioning on that target. Report the always-no-event control too.

Evaluate gameplay by clean exits, deaths, timeouts, budget cuts, ambiguous endings and the fraction of actions supplied by recovery. Only a final unshaped +1 with the player alive and no timeout counts as an exit. Verify every saved evaluation decision, caption and outcome log against a replay of the recorded sensors. This checks the model and recording integrity. It does not rerun the simulator. Two seeds cannot settle the value of multimodal input or establish unseen-level transfer.

When interrupted, pass `--resume` with the same training settings, local files and code revision. The program rebuilds from the last complete training recordings, checks their digests and discards only an incomplete session at the next expected index. Keep other runs in separate directories.

## Optional demonstrations and controlled comparisons

~~~sh
python -m binary.doom record --seed 14200001
python -m binary.doom record --seed 14200002
python -m binary.doom train --demos runs/doom/demos --out runs/hangar-demonstrations
python -m binary.doom train --vision flat --out runs/hangar-flat
python -m binary.doom train --fast --out runs/hangar-fast
python -m binary.doom train --merge --out runs/hangar-merge
~~~

The human recorder uses spectator controls. Use keyboard turns. The last button state in each four-tic interval is sampled, so rapid taps and mouse deltas are not a lossless control log. Use a new seed for each file. Keep validation sessions in a separate folder. `--demos` accepts human or imported training sessions with a matching IWAD. A successful human path provides an initial route. For the fixed-buttons control, use `play --repeat PATH_TO_RECORDING --out runs/hangar-repeat`.

To reuse an existing lossless pair from `record.py`, keep the original `.stream` and `.outcome` together. Import only training examples. Scripted exploration is labeled as imported experience and never reported as human play.

~~~sh
python -m binary.doom import-stream runs/doom/hangar-1.stream
python -m binary.doom train --demos runs/doom/imported --out runs/hangar-imported
~~~

The importer validates the source, sensor timeline and outcome alignment. It keeps the observation before each decision. The final unacted-on observation remains in the source recording. Missing or late packets stop conversion.

The flat and grid readers have different view signatures. Compare them on common physical targets and actual play, not the raw number of distinct signatures. Separate online runs will explore different trajectories. A clean test of representation alone requires fitting both on identical observations. Follow-up work includes that comparison, learned byte offsets, recovery from perturbed starts, more play against fixed controls and a held-out level. The immediate question is how the first autonomous player behaves on Hangar.
