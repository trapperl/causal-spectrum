# Can a binary predictor correct its own memory?

**After one bad tap, the model recovered its full memory in 5,110 of 5,120 simulated episodes by the 48th subsequent reading.** Half recovered and stayed correct by reading 12. In the matched clean episodes, 19 memories were changed incorrectly at least once. Without informative checks, none of the 5,120 damaged memories recovered.

The useful distinction is between a memory that appears wrong and one the evidence can uniquely repair. Here a single bad observation is usually repairable. Two simultaneous errors defeated the same method in every trial.

[Results by time and world](recovery-results/recovery.json) · [Learned checks for world 11](recovery-results/11.json) · [Memory model](SENSES.md) · [Reproduce](#reproduce)

## A hidden mistake

We kept the five trained event models from the [sensory experiment](SENSES.md). A model remembers a visual lane V, the latest tone A and the parity T of taps on pad B. These three summaries have 11 stored bits across tied implementations. The test compares **all 11 bits** with a pristine run. Getting a forecast right by coincidence earns no credit for memory repair.

The [simulator](recovery_world.py) continues each history for 64 steps. Each step includes a fresh tap on each touch stream and a reading from one randomly chosen extra sensor. We silently switch the reported pad of one relevant tap at a random step from 5 through 16. Every episode is replayed twice, once with the error and once without. All other events, readings and physical states are identical within a pair. Subsequent taps keep changing the state in both runs. A wrong parity remains wrong under any identical sequence of further taps.

Three of the five new sensors measure pairwise differences, V XOR A, V XOR T and A XOR T. Their order and polarity vary by world. Each useful measurement is independently flipped with 10% probability. The other two sensors produce random bits. Each reading includes its sensor index and one bit. No reading gives either desired forecast or identifies the damaged group. These redundant observations are an explicit addition to the simulation.

## What it learned

1. **Learn predictable readings.** The [trainer](recovery_train.py) replays 768 clean training histories per world with noisy sensors. It uses the [logic learner](logic_rules.py) to predict each sensor from current memory. It fits separate tables on two halves of the episodes and retains a nonconstant table only when both halves agree on every state. All five models identified the three informative sensors and rejected the two distractors. The evaluator checked each retained table against the hidden wiring.
2. **Choose when to intervene.** For each possible single-group flip the [monitor](recovery_model.py) compares the predicted reading before and after that edit. If only the edit predicts the observation, its evidence count increases by one. If only the current state does, the count falls by one, down to zero. Equal predictions contribute nothing. A unique leader reaching the threshold triggers an edit, after which counts reset. On 512 separate clean calibration histories per world, the model chose the smallest integer threshold that changed at most 1% of histories over 64 steps. Thresholds were 5, 5, 4, 4 and 4.
3. **Write the new memory.** The monitor changes the stored recurrent bits, including all tied implementations. The next tap updates this revised memory. No correct answer, error marker, corruption time or clean copy enters the monitor at test time.

We supplied the candidate edits, integer evidence update, calibration budget and preference for fewer edits described below. The sensor relationships, thresholds, timing and choice of memory came from data. The original model already had supervised training on final outcomes. The new monitor trained only with intact tap histories and the new observations. It saw no labeled mistakes.

## Why some apparently consistent corrections were wrong

In a development run on 2,560 episodes, the first monitor restored 2,476 memories. In 79 of the remaining 84, **all three groups were inverted**. A state and its complement predict exactly the same pairwise differences. For example, 001 and 110 both give 0, 1, 1 before any polarity changes. More readings of those differences cannot distinguish the two.

The project's [context argument](../docs/context.md) suggests grouping candidate states by identical columns of predicted readings. We added a second copy of the recurrence that sees the same observations, **including the false tap**, and receives no corrections. After the monitor proposes an edit, it looks up all states with the same predicted readings. It selects the one with the fewest changed groups relative to that second copy, keeping the proposal on a tie. This choice favors sparse mistakes. It requires extra memory and computation. It restored 2,555 of the 2,560 development cases.

This refinement was motivated by the development failures. We then compared both versions on a separate 5,120 episodes. The same five worlds were used throughout. The historical splits from the earlier study are called `challenge` (development, 96 initial frames) and `long` (comparison, 40 initial frames). The new streams were generated separately for each split. Each comparison world has 128 base histories with eight variants each and fresh continuation draws. These are paired simulations with shared structure.

## How quickly did the model recover?

Reading 1 is the check immediately after the bad tap. Counts include distracting readings. Time zero is the moment between seeing the tap and receiving that first check. An alarm is an edit proposal. First recovery means the memory matched at least once. Sustained recovery means it remained correct through check 48. We include every failed trial in the denominator.

| Reading | At least one alarm | Ever correct | Correct now | Correct from here through 48 |
|---:|---:|---:|---:|---:|
| 4 | 103 | 86 | 86 | 86 |
| 8 | 1,236 | 1,164 | 1,164 | 1,163 |
| 12 | 2,762 | 2,650 | 2,650 | 2,644 |
| 16 | 3,904 | 3,787 | 3,787 | 3,779 |
| 22 | 4,702 | 4,624 | 4,622 | 4,615 |
| 32 | 5,068 | 5,038 | 5,036 | 5,030 |
| 48 | 5,116 | 5,115 | 5,110 | 5,110 |

Of the 5,116 first proposals, 4,948 produced the correct memory immediately. Nine episodes returned to a wrong state at least once after recovering. Five never recovered. At check 48 we removed all checks and carried only the recurrent memory through 16 new ordinary steps. The same 5,110 memories remained correct and both forecasts matched in 5,110 episodes. Of 19 false interventions on 5,120 pristine controls, five episodes still had a wrong memory at the end of the 64 steps.

## Controls and failure cases

All conditions below use 5,120 paired episodes. Only the indicated input or rule changes. The clean column counts episodes with any erroneous memory during the full 64 steps. Conditions with very noisy checks or a low threshold sometimes changed state before the injected fault. The endpoint includes all trials. Timing histograms in the JSON cover only rows wrong at time zero, with already correct cases counted separately.

| Condition | Full memory correct at 48 | Clean episodes harmed |
|---|---:|---:|
| No evidence from checks | 0 | 0 |
| First unique lead, threshold 1 | 4,187 | 4,761 |
| Calibrated, without second copy | 4,950 | 19 |
| Calibrated, with second copy | 5,110 | 19 |
| Same method, perfect informative checks | 5,120 | 0 |
| Same method, 25% check errors | 4,610 | 797 |
| Same method, 50% check errors | 1,153 | 4,586 |
| One mistaken tone instead of a tap | 5,113 | 19 |
| Mistaken tone and tap together | 0 | 19 |

The tone control repeats the true last tone at the intervention step and corrupts that repeat in the test branch. With two simultaneous errors the correct state is two edits from the uncorrected copy. Its complement is one edit away. The evidence gives them identical support, so preferring the nearer explanation systematically selects the wrong one. The new mechanism needs a different kind of observation to distinguish them. Likewise, a threshold calibrated at 10% noise does poorly when sensor reliability deteriorates.

## Reproduce

Use Python 3.12 with NumPy 2.3.5. The checkpoints are already in the repository. From the root, run the following commands.

~~~sh
python -m pip install numpy==2.3.5
python -m unittest discover -s binary -v
python binary/recovery_train.py
python binary/recovery_bench.py --workers 3
python binary/recovery_verify.py
~~~

The [benchmark](recovery_bench.py) writes state and alarm histories, learned tables and scores to `runs/recovery`. Pass the same `--out` folder to all three scripts to change the destination. The [independent verifier](recovery_verify.py) uses physical sensor relationships as an evaluation key and checks every stored state and alarm in the two main methods, for both intact and damaged runs. It also recomputes first and sustained recovery times and compares generated reports with the published files.
