# Learning small rules and predicting unfamiliar combinations

**The learner identified the correct inputs for all 160 output rules and predicted 2,560 of 2,560 held-out states exactly across five synthetic worlds.** It learned only from single actions. After a restart halfway through 16 actions, it still predicted all eight final bits correctly in 40,960 trials.

The key distinction is between a new combination of familiar facts and a fact the data never settled. The model succeeded on the first. It withheld a prediction when two rules agreed on all observations and could disagree on a missing input.

[Results](logic-results/logic.json) · [20 fresh worlds](logic-results/stress.json) · [Independent checks](logic-results/audit.json) · [Example saved rules](logic-results/11-exact_128.json) · [Run locally](#reproduce)

## What the learner discovered

The [earlier motion model](README.md) learned how to move bits between locations. Its transformations preserve the number of active bits. The [new learner](logic_rules.py) reuses the packed signatures and searches for small groups of inputs that jointly determine an output. It works entirely with bits and integer counts. This is a separate extension on the binary branch. The JEPA weights play no role.

For example, number the eight state bits from 1 to 8, left to right. In world 11 under action C, the learner picked bits 4, 6 and 7 for the first output. Its learned table is equivalent to

```
next bit 1 = bit 4 XOR (bit 6 OR bit 7)
```

It received examples of the before and after states grouped by action. It had no list of named gates, relevant input indices, target expressions or intermediate results. We supplied the action boundaries, input and output channels, and the assumption that each one-step output uses at most three inputs. The outputs are supervision.

Action order matters. In that same world the all-zero start was withheld. Applying A then B predicts `10101111`. Reversing the actions predicts `00011000`. Both matched the simulator. Across five worlds, 3,802 of 3,840 unordered action-pair and state combinations gave different endpoints when reversed. The model got both directions right on all 3,802.

## How the project math enters

The [context proof](../docs/context.md) asks when a substitution can leave every relevant answer unchanged. Here a candidate subset of input bits partitions training examples. If two examples agree on the selected inputs but demand opposite answers, that subset has lost a necessary distinction. The exact learner rejects it. It chooses the smallest remaining subsets and stores the observed answers in local truth tables. When equally small explanations disagree or evidence is missing, the corresponding bit is unresolved.

For twelve inputs there are 299 candidate subsets of size zero through three. At a fixed width limit the search is polynomial in the input count. Searching arbitrary widths can require exponentially many subsets. The proof concerns complete contexts. Its use on a finite sample is a modeling choice, and an unseen context can invalidate a merge.

The [closure discussion in R136](../docs/quantum.md) motivates testing whether the retained state remains useful across later actions. In this experiment the state is fully observable initially. We supplied the eight-bit memory and the rule that feeds each forecast into the next step. The experiment measures whether learned transitions preserve what the next calculation needs. It does not test discovery of a memory architecture.

## What was held out

Each [world](logic_world.py) has eight state bits, four independent distractor bits and four action IDs. Each action permutes the channels and conditionally flips pairs of bits using other bits. The simulator is reversible and preserves the parity of the number of active bits. The learner is never told either property.

For each world, training used the 128 states of one parity and evaluation used the other 128. The choice of parity alternated between worlds. Every intermediate test state stayed on the held-out side. No training sequence contained more than one action. During a sequence the only changing inputs from outside were the requested action and fresh distractors.

This split deliberately covers each local input pattern. In fact any six of the eight state bits have every possible setting in both halves. Two competing rules using at most three state bits each can therefore be distinguished on the training half whenever they differ anywhere. Distractors could still create accidental matches. The learner selected none of them in the full primary experiment. All 720 local table entries were observed.

## Results

A state counts as correct only if all eight predictions are present and correct. One wrong bit makes the state wrong even if another is missing. Withheld means at least one bit was missing and none was wrong.

| One-step method | Exact / 2,560 | Wrong | Withheld |
|---|---:|---:|---:|
| Copy current state | 31 | 2,529 | 0 |
| Best one-to-one rearrangement of bits | 382 | 2,178 | 0 |
| Best input, complement or constant per output | 834 | 1,726 | 0 |
| Learned rules limited to two inputs | 0 | 0 | 2,560 |
| Learned rules up to three inputs | 2,560 | 0 | 0 |
| Shuffled outcomes, error-tolerant fitting | 0 | 2,518 | 42 |

The permutation baseline optimizes the earlier model's family of transformations for this task. A nearest-neighbor control that returns an old outcome necessarily fails exact matching under the parity split. Its outputs all have the wrong parity. The stronger single-input baseline got 17,022 of 20,480 individual bits right but only 834 full states. A separate one-step world of arbitrary tables with three essential inputs per output also yielded 2,560 exact states.

The main checkpoints contained 80 one-input, 20 two-input and 60 three-input rules. Each of the five JSON files occupies 762 bytes. A separate evaluator reconstructed the learned tables over every combination of state and distractors, including training states. It matched the simulator on 81,920 input, action and seed combinations. This is a consistency check.

### Using the learned rules from memory

| Single-action training followed by | Correct final states | Evaluated |
|---|---:|---:|
| All two-action sequences | 10,240 | 10,240 |
| All four-action sequences | 163,840 | 163,840 |
| 64 sampled eight-action sequences per world | 40,960 | 40,960 |
| 64 sampled sixteen-action sequences per world | 40,960 | 40,960 |
| Same sixteen steps, restart at step eight | 40,960 | 40,960 |
| Replace the saved intermediate state with zeros | 192 | 40,960 |
| Replace it with the preceding trial's state, wrapping at the start | 2 | 40,960 |

The [restart process](logic_replay.py) receives the saved rules, eight predicted bits per trial, the next actions and distractors. It receives no expected responses. Erasing the state reduced individual bit accuracy to 50%. Reversibility explains why most incorrect intermediate states never recover. These repeated trajectories reuse five finite worlds and their rules.

**Combining small rules produced dependencies larger than the search limit.** After 16 actions, 2,474 of the 2,560 final output functions depended on all eight original bits. For each bit, the [audit](logic_verify.py) checks whether flipping it can change the output for at least one of the 256 possible starting states. Different bits can matter in different contexts.

### Fresh worlds and failure cases

After the first run, we repeated the one-step experiment on 20 new worlds with random disjoint halves and varied the number of examples per action. Each world was trained separately. This tests the learning method on new problems. A single model did not transfer between worlds.

| Clean examples per action | Exact / 10,240 | Wrong | Withheld |
|---|---:|---:|---:|
| 16 | 3,974 | 286 | 5,980 |
| 32 | 9,876 | 0 | 364 |
| 64 | 10,240 | 0 | 0 |
| 128 | 10,240 | 0 | 0 |

A strict consistency test is fragile to contradictory observations. With 5% training-output noise in the primary run it withheld all 2,560 states. We also tried an integer rule that minimizes twice the training errors plus the number of table cells. Each cell takes the majority answer, with ties unresolved. We chose that penalty by hand.

| Noise on the 20 new worlds, 128 examples per action | Exact / 10,240 | Wrong | Withheld |
|---|---:|---:|---:|
| 5% training output flips, error-tolerant | 10,240 | 0 | 0 |
| 10% training output flips, error-tolerant | 10,194 | 0 | 46 |
| 20% training output flips, error-tolerant | 8,912 | 482 | 846 |
| 5% training state flips, error-tolerant | 10,240 | 0 | 0 |
| 5% test state flips, clean exact training | 6,748 | 3,492 | 0 |

A single corrupted starting state is particularly difficult. These actions map different starting states to different endpoints. With no redundancy, a corrupted state looks valid. The next useful test is whether a second, independently noisy observation can help the model revise its state estimate before it acts.

Two smaller controls tested the limits of identifiability. With the input pair 11 missing, OR and XOR produced identical training answers. The model withheld all 16 ambiguous queries. With a four-input parity rule outside the search limit, it withheld all 64 queries. A missing cell can also make a simpler rule appear sufficient, so abstention is not guaranteed on all incomplete data.

## Reproduce

Run from the repository root with Python 3.12 and NumPy 2.3.5. A CPU is sufficient. The commands write fresh models to `runs/logic` and do not change the archived results.

~~~sh
python -m pip install numpy==2.3.5
python -m unittest discover -s binary -v
python binary/logic_bench.py train
python binary/logic_bench.py test
python binary/logic_stress.py
python binary/logic_verify.py
~~~

The [runner](logic_bench.py) uses separate training and test invocations, checks file hashes, and checks predictions on every possible input before and after reloading. The [controls](logic_controls.py) and [stress study](logic_stress.py) are reproducible from their fixed seeds. Pass the same `--out` directory to all four script invocations to keep another run separate.
