# Was the first guess wrong, or did the world change?

**Sometimes both happened.** In 2,033 simulations, a wrong first guess became correct after the world changed. Checking only the final state would make the original mistake invisible. The model trained with clean histories correctly identified 1,992 of these cases, made two errors and left 39 open.

We reopened all 17,393 cases that the [previous policy](DEFERRAL.md) deferred at its first decision. The opening three-device majority supplies a **provisional guess**. The system had made no commitment. A delayed log now provides three noisy measurements at each of 16 timestamps. The model reconstructs the history after receiving the log. This tests retrospective inference during a wait, with no measurement of live detection latency.

[Masked training results](change-results/masked.json) · [Selective results](change-results/change.json) · [Learned dictionary and thresholds](change-results/policy.json) · [Reproduce](#reproduce)

## What the model learned

Both versions reuse the [two competing memories](EVIDENCE.md), the learned sensor response tables and the [groups of devices that fail together](SOURCES.md). A reading votes for one memory if that memory alone predicts it. Within each timestamp, a source group casts a single vote in the direction of its net support. The net across groups is positive for the provisional guess and negative for its alternative.

Write this net vote as $v_t$ and let $z_t$ be 0 for agreement with the provisional guess or 1 for its opposite. Both algorithms seek a high integer score

$$
S(z)=\sum_t v_t(1-2z_t)-\lambda\sum_{t>1}[z_t\ne z_{t-1}].
$$

The first term rewards agreement with the measurements. The second charges for each state change. The two questions we score are whether $z_1=1$ and whether any transition occurred. We designed the questions, two-state description, scoring form and candidate costs. The model has a timestamp and a device ID for each reading. It never sees the actual state, schedule or scoring key at test time. The opening majority sets the orientation of the two states. We do not add the original vote margin again.

### Learning from hidden sensor readings

The [masked experiment](change_masked.py) removes the third report at each time and every other report from the same learned source group at that time. It predicts the hidden reading using the rest of the log. The switching cost that best predicted 83,856 held-out readings from 5,241 training examples was 3, with 13,430 mismatches. We tried all integer costs from 0 through 12. This stage needed **no clean histories, switch labels or switch times**. Earlier stages used trusted reference episodes to learn the response tables and source groups.

For each possible state, the algorithm keeps the best score ending there. At the next time it can stay or pay to switch. It saves the winning predecessors and reconstructs the path backwards. This two-state Viterbi calculation takes linear time and linear storage for a log, even though a length-$T$ binary sequence has $2^T$ possible histories. The state space is fixed here. This bound says nothing about the cost of discovering a large state space. The decoder uses Boolean states and integer arithmetic. It can switch any number of times and always answers.

### Learning from clean training histories

The [selective version](change_train.py) also sees the simulator's clean reference sequences during training. It retains the 28 distinct bit patterns in those sequences. Two stay fixed and 26 switch once. The training world allowed 2 to 14 initial records before a switch. This decoder assumes at most one switch.

The [context equivalence argument](../docs/context.md) applies with timestamps as contexts. Two histories that predict identical bits at every visible time have the same visible signature. In this simulator they also have the same noise law. No measurement at those times can distinguish them. The [decoder](change_policy.py) uses the project's packed signatures to identify such collisions. If the best pattern shares a visible signature with a different diagnosis, it withholds judgment even if the change penalty favors one of them.

For each of four diagnoses the decoder takes the best pattern score. Among equally good switch times it picks the earliest. It learned to require a lead greater than 2 over the next diagnosis and to charge 2 for a change. Training compared 338 combinations of vote unit, penalty and cutoff. We charged 100 for a mistake and 5 for an abstention. The best group-based rule cost 3,590 on training data. The best device-based rule cost 4,645. The abstention option and the equivalence check were designed into the system.

## Results on the same opening cases

The [simulator](change_world.py) replayed each opening from the earlier five worlds. There were 4,837 ties after grouping votes, and the raw majority was initially wrong 4,039 times. Each new log started in the true opening state. A fair coin selected a switch to the other candidate after 3 to 13 records, yielding 8,760 changes and 8,633 stationary cases. Within each timestamp, devices share upstream errors with probability 12% per source and have an independent 3% local error. Errors refresh at the next time. All new measurements distinguish the candidates in the absence of noise.

We used separate training histories. The test set reuses 5,120 underlying sensory histories with repeated initial measurement draws. The selected cases are correlated simulated trials in familiar worlds. Results describe these runs.

| Rule required to answer every case | Both judgments correct | Accuracy |
|---|---:|---:|
| Compare first and last timestamp | 14,773 | 84.94% |
| Compare majorities of first and last three | 17,077 | 98.18% |
| Compare majorities of first and last four | 17,163 | 98.68% |
| Unrestricted paths, zero cost to switch | 12,513 | 71.94% |
| Unrestricted paths, masked training | 17,016 | 97.83% |
| Clean training histories, count devices | 17,061 | 98.09% |
| Clean training histories, count groups | 17,209 | 98.94% |
| Same group model, shuffle timestamps within each case | 11,441 | 65.78% |

The simple four-record comparison beat the masked version here. The clean-history version gained only 46 correct cases over that comparison. We included multiple window widths to show sensitivity to this design choice. The timing shuffle is a stress test of the fitted model. For forced decisions ties go to the lowest numbered diagnosis in the following table, and tied endpoint votes favor the proposal.

| Actual history | Correct | Wrong | Open |
|---|---:|---:|---:|
| 0 · Initially right, stable | 5,976 | 22 | 629 |
| 1 · Initially right, changed | 6,574 | 10 | 143 |
| 2 · Initially wrong, stable | 1,807 | 6 | 193 |
| 3 · Initially wrong, changed | 1,992 | 2 | 39 |
| **Selective total** | **16,349** | **40** | **1,004** |

The selective rule answered 94.23% and got both judgments right on 99.76% of answers. It inferred the correct **present** state 16,370 times. In 21 cases two wrong judgments cancelled. Writing the inferred present state back into the recurrent memory produced 16,370 correct pairs of forecasts after 16 further ordinary taps. Among all 8,760 changes, the model got both judgments and the exact boundary right 6,913 times. Allowing a one-record error raised that to 8,190.

## When the same ending hides two pasts

For every provisional guess we made a matched pair of continuations. In one, the other memory was correct all along. In the second, the guess was correct until a switch. We fixed the proposal, the device and sensor choices and every noise draw. The readings are identical after the switch. This deliberately balanced counterfactual test gives equal weight to the two histories regardless of the opening guess's usual reliability.

| Visible timestamps | Forced choice between the two pasts | Correct with four options and abstention | Wrong | Open |
|---|---:|---:|---:|---:|
| Last two | 50.00% | 0 | 0 | 34,786 |
| First one and last two | 91.05% | 18,604 | 1,013 | 15,169 |
| First two and last two | 96.89% | 25,761 | 548 | 8,477 |
| All 16 | 98.98% | 32,635 | 67 | 2,084 |

For the two-way control we restricted the decision to diagnoses 1 and 2. With only the last two records, any deterministic choice has to give the same answer to both members of each pair. Exactly one answer is correct. The four-way model withheld every time because of the equivalence check. With all records it got both members of 15,491 pairs right.

## A change that reverses itself

The masked model was trained on logs with at most one change. We tested it with **no refitting** on 17,393 new matched pairs. Each pair shared its true starting state, ending state and all noise. One stayed fixed. The other switched after 3 to 6 records and switched back after 10 to 13 records. All observations in the first and last three records are identical within each pair. The model saw each log separately.

| Rule | Initial judgment and exact count correct, stable | Same, two switches | Combined | False alarms on stable logs |
|---|---:|---:|---:|---:|
| Vote in three consecutive windows of 5, 6 and 5 records | 17,346 | 15,202 | 93.57% | 47 |
| Masked model | 16,908 | 16,627 | 96.40% | 485 |

On the two-switch logs the masked model recovered the initial judgment and number of switches 95.60% of the time. It got the entire 16-step sequence exactly right on 10,800 logs, or 62.09%. The window rule raised fewer false alarms and did better on just detecting whether anything changed across the balanced pairs, 98.96% versus 98.28%. These controls are exploratory. Neither uses the clean test histories to tune parameters.

## A failure that more computation cannot repair

Keep the world stationary. Starting at the simulated switch time, invert every device's response. All distinguishing sensors have opposite predictions for the two candidate states, so inverting the responses has exactly the same effect on the recorded bits as changing the state. We verified byte-for-byte equality of all reports in all 8,760 paired switch cases.

The clean-history model misdiagnosed 8,572 of those stationary cases, got six right and left 182 open. Its dictionary had no sensor-reversal hypothesis. Adding that hypothesis could reveal the ambiguity. Choosing the actual cause would require evidence that responds differently to the two explanations, such as an independently calibrated reference sensor or a probe of a known state. This is a structural limitation even with the full history.

## Scope and next test

This is an experimental binary predictive-memory system separate from the earlier neural JEPA runs. It uses ideas related to [predictive state representations](https://papers.nips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html) and [change-point detection](https://arxiv.org/abs/0710.3742). The contribution tested here is how the project's equivalence classes, learned source groups, saved candidate states and integer path scores work together. These experiments establish neither architectural novelty nor a hardware advantage.

A useful next benchmark would mix physical changes with source failures and allow the model to choose a costly independent check. Score wrong decisions, missed changes, false alarms, delay and the number of checks against a simple voting rule and a conventional hidden Markov model. Unseen devices and real sensor logs would test transfer beyond this simulator.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 from the repository root with the existing binary checkpoints. No GPU is required.

~~~sh
python binary/change_train.py --out runs/change
python binary/change_bench.py --out runs/change
python binary/change_masked.py --out runs/change
python binary/change_verify.py --out runs/change
python -m unittest discover -s binary -v
~~~

The [benchmark](change_bench.py) saves per-case arrays and aggregate counts. The [verifier](change_verify.py) reconstructs observations in physical coordinates, repeats the parameter searches, checks the selected diagnoses and compares unrestricted paths to an independent optimization over constant segments. The verifier uses the same simulator for noise draws. Two full runs produced identical JSON and NumPy archives. The repository stores the aggregate files and learned policy. Running the commands regenerates the individual traces.
