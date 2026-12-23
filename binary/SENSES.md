# When does a remembered sound matter?

A parcel is approaching a fork. Tones and taps have stopped. A light comes on. Which exit will the parcel take, and will an indicator light up?

**The binary learner predicted both outcomes in all 10,240 held-out simulations.** It found three relevant sources among nine. It kept the last tone, toggled a bit for each tap on pad B and learned which memory the final light made relevant. When we gave it another episode's memory just before the light, exit accuracy dropped to 48.0% and indicator accuracy to 49.7%.

[Scores and source audit](sense-results/senses.json) · [Changed outcomes](sense-results/roles.json) · [Grouping study](sense-results/exclusive.json) · [Example checkpoint](sense-results/11.json) · [Reproduce](#reproduce)

## What the model saw

The [simulator](sense_world.py) generates three light strips, three sound streams and three pairs of pressure pads. One source of each kind affects the future. Each world shuffles their positions. A quiet interval separates the earlier sounds and contacts from the final visual cue. Two versions of the learner get the same episodes.

- **Events.** Fixed adapters read a 2 × 4 light pattern, 16 samples of a square wave or two pressure values. Each of nine anonymous channels reports silence or one of two events.
- **Bytes.** The [shared input code](sense_bytes.py) receives 78 shuffled signed bytes per frame. It ignores the two lowest bits for activity detection and tests the sign of each active value. It also compares signs by XOR within columns that were always active together during training. Comparing signs can distinguish two tones even when a random polarity shift flips the entire waveform.

Neither version receives modality names, the relevant indices, intermediate memory states or the formulas for the outcomes. Training does provide the final pair of answers for each episode. The byte version still gets frame timing, signed sample boundaries, a common amplitude range and stable positions within each world. It has no image, audio or pressure decoder. It has not learned to parse arbitrary files.

## What was supplied and what was learned

The [memory learner](sense_memory.py) starts at zero and keeps its state during silence. For a non-silent event it tries all 16 Boolean functions of the old bit and the new event bit. The same library is available to every channel. It groups candidate summaries whose final values match across training episodes, allowing for inversion. Constant summaries are discarded.

The [previous logic learner](LOGIC.md) then searches for the smallest combination of up to three summaries sufficient for each answer. The [context proof](../docs/context.md) gives the test. If two training examples agree on the selected bits but require different answers, the proposed summary lost a distinction that matters. We keep tied explanations. When they disagree in a way that could change the answer, the learner withholds that bit.

The connection to [R136](../docs/quantum.md#r136) is a design question. Which distinctions must survive for a later observation to make them useful? This is a classical, supervised Boolean search with integer counts, separate from the neural JEPA experiments. Equality on observed histories alone gives no proof of future equivalence. Searching subsets of up to three summaries grows cubically in the number of summaries. Expanding the allowed width can make search expensive.

All five event models retained three groups out of 63 distinct candidates. They represented the final light V, the latest tone A and whether an odd number of taps hit pad B, T. Each byte model retained three groups out of 99. The source audit used the hidden wiring **after** fitting and found exactly the three relevant sources in both versions in every world. The resulting behavior is equivalent to the following rules.

- If V is zero, the exit follows A. Otherwise the exit follows T.
- The indicator is V XOR A XOR T. Every sense matters to it.

A group can contain several rules that training cannot distinguish. Keeping all alternatives uses 11 logical state bits for events and 24 for bytes, stored in byte arrays. These counts exclude code, tables and preprocessing. The light appears only once, so we cannot infer what repeated lights would do.

## Tests on new histories

Each of five models per input format trained on 768 ten-frame episodes in its own world. Each of 96 base histories has eight variants covering all combinations of V, A and T. Rows were shuffled. Group identities are used for evaluation and for sampling a smaller training control. No complete input history repeats between splits. The challenge is remembering new sequences and handling greater length. Every combination of the three hidden facts was present during training.

| Test | Frames | Pulses per historical stream | Both right, events | Both right, bytes |
|---|---:|---:|---:|---:|
| Same length | 10 | 2–4 | 2,560 / 2,560 | 2,560 / 2,560 |
| Longer | 40 | 5–9 | 5,120 / 5,120 | 5,120 / 5,120 |
| Longest | 96 | 12–20 | 2,560 / 2,560 | 2,560 / 2,560 |

On the longest test, [matched pairs](sense_pairs.py) differed in one event with timing, distractors and other events held fixed. Changing the last tone switched the predicted exit in all 640 pairs where the light selected sound. It changed the exit in zero of 640 pairs where the light selected touch. The same pattern held for a changed tap with the lanes reversed. Changing the light switched the exit exactly when the memories disagreed. The indicator flipped on all 1,280 pairs per sense.

## Controls and failures

Each cell counts correct, incorrect and withheld answers, in that order, on the same 2,560 longest episodes. Each outcome is balanced. A withheld answer receives no credit. The separate field `forced_zero_correct` records what would happen if every withheld answer became zero.

| Condition | Exit, correct / wrong / withheld | Indicator, correct / wrong / withheld |
|---|---:|---:|
| Events, intact or reloaded | 2,560 / 0 / 0 | 2,560 / 0 / 0 |
| Bytes, intact or reloaded | 2,560 / 0 / 0 | 2,560 / 0 / 0 |
| Events, one training row per base history | 2,560 / 0 / 0 | 2,560 / 0 / 0 |
| Events, final frame alone | 0 / 0 / 2,560 | 0 / 0 / 2,560 |
| Events, memory shuffled across episodes | 1,228 / 1,332 / 0 | 1,272 / 1,288 / 0 |
| Events, memory cleared | 640 / 640 / 1,280 | 0 / 0 / 2,560 |
| Events, only most recent values available | 1,922 / 638 / 0 | 1,028 / 1,020 / 512 |
| Events, remove sound or remove touch, separately | 1,920 / 640 / 0 | 0 / 0 / 2,560 |
| Events, remove sight | 1,280 / 0 / 1,280 | 0 / 0 / 2,560 |
| Events, flip 1% of earlier event values | 2,356 / 204 / 0 | 2,184 / 376 / 0 |
| Events, flip 5% of earlier event values | 1,936 / 624 / 0 | 1,488 / 1,072 / 0 |
| Bytes, no sign comparisons | 1,876 / 684 / 0 | 1,288 / 1,272 / 0 |
| Bytes, rearrange columns after training | 160 / 168 / 2,232 | 64 / 64 / 2,432 |

A [new process](sense_replay.py) received only the checkpoint, stored bits and final frame. The forecasts matched uninterrupted runs exactly. Shuffling or erasing that memory, flipping events or changing byte positions used frozen models. The remaining controls were refit. For incomplete inputs or noisy labels we allow approximate rules, minimizing twice the training errors plus the number of truth-table cells. Tied cells stay unresolved.

Even clean signals have small amplitude jitter that leaves the event values intact. The 5% error test independently flips non-silent historical event values, keeping their times and the final light fixed. A single erroneous toggle can change the whole tap count's parity. With both outcomes required, that test fell from 2,110 / 2,560 at 10 frames to 1,433 / 2,560 at 96 frames. The model has no error correction for this failure.

## Changing which memory matters

For an exploratory [role reversal](sense_transfer.py) we kept the same signals and changed only the two outcomes. Now the sound summary must track an odd number of high tones, and touch must remember the last pad. The original matched groups need not be balanced for this changed task.

- Frozen models got both answers right in 564 of 2,560 long trials.
- Refitting the event model from the new outcomes exchanged the two update rules in all five worlds and recovered 2,560 / 2,560. The old latest-value tables were codes 5 and 10, equivalent up to inversion. Code 6 toggles on a one.
- Refitting the original byte model in exact mode left both answers unresolved on every trial. Separate pad columns can track how often each fires modulo two. With silence holding each bit fixed, they cannot preserve which of the two fired last. For instance, A then B and B then A give each individual column the same non-silent history.

We then added a [candidate grouping operation](sense_exclusive.py). Look for activity patterns that never occur together in a frame but can occur at the same frame index in separate episodes. Propose a combined source whose value tells which member fired. If both fire or neither fires, that candidate gives no event. This is a human-designed option motivated by the failure. The search finds the pairs from training samples and chooses which to use from the outcomes.

In each world all six proposed pairs came from matching physical sources. They joined the two halves of each light strip and the two pads of each pressure sensor. The refitted model retained a pair for the relevant touch source and an equivalent way to read the light. Mutual exclusion alone need not imply a common physical source in other data.

We checked the new option in **ten additional worlds** (801–810), fitting each separately on 768 short episodes and testing on 64 groups of eight long variants. The table counts trials where both answers were correct. Each column uses the same solver before and after adding the option.

| Reversed task, 96 frames | Exact fit | Approximate fit allowed |
|---|---:|---:|
| Original byte features | 0 / 5,120, all withheld | 2,200 / 5,120 |
| With candidate pairs | 5,120 / 5,120 | 5,120 / 5,120 |

The grouped version also solved the original task in these worlds. This tests retraining with new labels and layouts drawn from the same generator. It leaves open whether a fixed model could recognize a change, infer new timing or adapt without fresh supervision.

## Reproduce

Run from the repository root with Python 3.12 and NumPy 2.3.5. No GPU or downloaded dataset is needed. To use a separate output directory, pass the same `--out` path to every script.

~~~sh
python -m pip install numpy==2.3.5
python -m unittest discover -s binary -v
python binary/sense_train.py --workers 3
python binary/sense_bench.py --workers 3
python binary/sense_transfer.py
python binary/sense_exclusive.py --workers 3
python binary/sense_verify.py
~~~

The [trainer](sense_train.py) and [evaluation](sense_bench.py) write to `runs/senses`. Each main world has a JSON checkpoint, an array of 96-frame predictions and a separate scoring key. [Verification](sense_verify.py) compares generated reports with the published ones, replays saved tables with a second interpreter, checks restart predictions and recomputes scores. The [example of discovered pairs](sense-results/exclusive-11.json) includes both the original and revised rules.

A useful next test is to vary sensor delays and allow missing pulses. Can the learner detect when a memory has become unreliable and request a fresh observation before committing?
