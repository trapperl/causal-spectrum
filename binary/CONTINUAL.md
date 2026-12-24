# 090–092 · When to expect change, learn a rule and recall it

[Previous design](ADAPT.md) · [Runner](continual_run.py) · [Tests and execution](continual_job.sh) · [CPU fingerprints](continual-results/cpu.json) · [Compute protocol](../COMPUTE.md)

In [088](../results/088-multiple-futures/report.md), weighting possible futures helped during material changes, but the cumulative estimate of risk increased just after a switch. In [089](../results/089-unfamiliar-physics/report.md), the learner acquired a fourth rule when given a learning window. These studies separate three questions.

| Study | Evidence available to the learner | Main comparison |
|---|---|---|
| [090](continual_timing.py) | How long the inferred material has persisted | Timing learned on separate boards versus the overall rate, 088's running estimate and a single forecast |
| [091](continual_discovery.py) | Errors from all currently stored rules | Creating a new table versus selecting among familiar rules or learning without a command input |
| [092](continual_recall.py) | The same errors in an uninterrupted stream | Keeping several learned tables versus overwriting the only one |

All three are independent. Each rebuilds the same three-material integer model from [081](../results/081-hidden-material/report.md) using 128 training boards of side 64. Require the published selected inputs and model digest. Compile its 531,441 votes into 177,147 output bytes. The old materials slide with the command, slide against it or fall vertically only. Only the scorer runs the reference simulation of the target world. Forecasts are committed before their outcomes are revealed.

## Common setup and limits

Use 24 independent test boards or matched pairs of side 128, known commands, visible walls and obstacles, external rain and drainage. The harness supplies the conversion between board widths, the ten positions learned in 081, the intervention inputs and the scoring rules. Exclude the outer rim and two externally edited rows from comparisons and updates. Each observed transition supplies **15,624 interior cell examples**. Repeated cells, steps, material changes and twins are not independent replicates.

The underlying learner counts outputs by prefixes of ternary input keys and adds integer votes with the shrinkage and weighting used in 089. Integer arithmetic suffices for prediction and updates. Use floating point for reporting and evaluation. No new dependencies, downloads or neural training. A successful trial here would establish behavior in these controlled grid worlds. It would leave open the effects of noise, partial observation, different geometry and materials requiring other inputs.

## 090 · Does elapsed time improve eight-step forecasts?

[Experiment](continual_timing.py) · [Tests](test_continual_timing.py) · [088 path generator](adapt_futures.py)

Use 64 separate worlds for learning timing and 24 new worlds for evaluation. Both have one calibration transition, then 128 steps with three hidden changes among familiar materials and a minimum dwell of 16 steps. The estimator receives neither that minimum nor the schedule. Each board has one random command stream. The external interventions for an eight-step block are known at issue.

1. On the timing boards predict all three material outcomes before each observation. Infer the material with the fewest mismatched interior cells, breaking ties by lowest code. A change in this inference resets elapsed time to zero. Start at zero after calibration.
2. For each disjoint eight-step block, count whether any inferred change occurred. Index the two counts by elapsed time **at the start** of that block, in bins of four steps. Keep a pooled count for the age-blind control. Freeze the 264-byte table before generating the scored boards.
3. On each test board use its own observed past to compute age. If the training bin contains c changed and q quiet blocks, give a switch probability of (1 + c) / (5 + c + q). An empty bin gives one fifth. The equivalent integer weights are 16 × (4 + q) for staying and 1 + c for each of the 16 switching paths.
4. Lock all paths before observing any of the next eight outcomes. Each path feeds back its own predictions. The supplied paths cover staying or switching to either alternative at any of the eight steps. A second switch in one block is outside this design. One-step observations can affect the next block only.

Compare with 088's cumulative estimate on that board, the pooled estimate from the same training worlds, a fixed 20% risk and a single path that never switches. Report actual versus inferred changes, risk on disrupted and quiet blocks, and risk in the block immediately after a detected change. Report the change-event Brier score (squared error for whether a switch happens) separately from the normalized three-class Brier score at step eight (half the sum of squared cell probability errors). Lower is better in both. For the endpoint include accuracy, all interior cells and the subset where the three true one-step updates from the same observed seventh frame differ. That frame and mask are scorer-only.

| Required check | Criterion |
|---|---|
| Predicting a change | Supported event Brier gains over cumulative and pooled estimates |
| Timing matters for the board | Supported endpoint Brier gains over cumulative and pooled estimates on sensitive cells overall |
| Revisit the missed 088 comparison | Supported endpoint Brier gain over the single path on sensitive cells overall |
| Protect quiet periods | Lower bound for sensitive accuracy change versus single on quiet blocks above −0.01 |

Require all four. Report the comparison with fixed 20% separately. Give the breakdown for 72 disrupted and 312 quiet blocks even on a miss. The training and test generators share a schedule distribution. Smoke and pilot use shorter runs with correspondingly shorter minimum dwell, so their scores cannot stand in for the full experiment.

## 091 and 092 · How memory changes

[Shared memory](continual_memory.py) · [Memory tests](test_continual_memory.py) · [Integer voter](adapt_law.py)

Start each stream with three immutable familiar tables, the normal material active and up to four empty slots for learned tables. There is no preloaded table for either new material. Predict from the last active code. Also save each available candidate prediction. After observing the real frame, find the candidate with the fewest wrong interior cells. Ties go to the lowest code. Use the following fixed policy.

| Smallest error | Action after observation |
|---|---|
| At most 1% | Select the best table without writing counts |
| Above 1% through 5% | Select the best table. Refine it with this transition if it is a learned table |
| Above 5% | If the active learned table has never received this command, extend it. Otherwise start fresh counts in the next slot |

On a write, update from the observed input keys and true interior outputs, then recompute all 177,147 integer votes of that slot. When all slots are full, replace the oldest allocation in circular order. A zero-slot selector can only select the best familiar rule. The estimator sees no true material code, target mask or change notification. It has no prescribed learning interval during the stream. Novelty detection here means allocating a slot. The thresholds, capacity limit, coverage rule and replacement policy are supplied design choices.

During development, allocating above 1% alone sometimes duplicated a partly learned rule on the small 091 profile. The refinement band was introduced on development data before scoring. Keep the same thresholds in both studies, with the same pass criteria. A new law that differs on only a few cells could escape detection. Two consecutive unfamiliar laws on different commands could also be combined into one table.

Each allocated slot reserves 1,417,176 count bytes and 59,049 compiled output bytes. The implementation reserves the full capacity per board, including unused slots. Report occupied slots, writes, allocations and cumulative work separately from the three shared familiar tables and small routing state. A lookup count includes empty slots with sentinel outputs, so it is an implementation cost. The CPU handles matching and routing. Check the keys, candidate outputs, updated counts and all integer votes against CUDA. Commands alternate within independently randomized adjacent pairs in both studies, ensuring early exposure to both directions.

## 091 · Can the learner decide when to learn?

[Experiment](continual_discovery.py) · [Tests](test_continual_discovery.py)

Use 24 matched pairs with the same starting board and interventions. Both twins have three unannounced changes in 32 observed steps. The zero-based switch indices are randomly drawn from 4–7, 12–15 and 20–24. Both start in a random familiar material and see the same first two familiar switches. At the third, one randomly assigned twin gets 089's new diagonal-only material while the other switches to another familiar material. The new material moves diagonally down in the commanded direction if both side and landing sites are clear. Otherwise it stays put. It never falls straight down.

After the stream freeze all tables and active codes before opening fresh paired boards. Score four more one-step predictions under the final materials. No transfer updates or reselection. Compare the four-slot learner with a familiar-only selector, the same learner with the command held at zero in learned keys and coverage, and persistence. The masked control still has commands for familiar predictions and may allocate different slots for different directions. Show its allocations.

A diagnostic cell is one where all three true familiar transitions would disagree with the new law. This makes the familiar selector intrinsically weak there. Also require command-masked comparisons and motion over **all** interior cells. Motion IoU is the number of correctly predicted changes divided by the union of real and predicted changes. All 091 and 092 forecasts start from the latest observed board.

| Required check | Criterion |
|---|---|
| Detection | Allocate within two observations in at least 90% of novel episodes |
| Selectivity | At most 1% false allocations on familiar switch steps and separately on familiar non-switch steps of the all-familiar twin |
| Duplication | At most 10% of episodes have multiple allocations during the novel phase |
| Recovery | At least 80% diagnostic accuracy in the final two learning steps, with supported gain over the surprise prediction |
| Transfer | At least 80% diagnostic accuracy on the new board, with supported gains over both masked and familiar controls |
| Movement | At least 0.80 motion IoU on the new board with both supported gains |
| Exposure | At least 5% activity and 5% diagnostic coverage during novel transfer |
| Familiar control | Lower bound for transfer motion gain on the all-familiar twin above −0.01 versus the familiar selector |

Report all eight, the learning curve, detection delays and missed events. Returning to an earlier law on the same board is tested in 092.

## 092 · Can the learner reuse an earlier discovery?

[Experiment](continual_recall.py) · [Tests](test_continual_recall.py)

Each of 24 boards runs continuously for 72 steps without resets. Nine intervals last 6–10 steps apiece in randomized order of lengths. Familiar intervals alternate with four unfamiliar ones. The learner encounters two new laws, then encounters each again in the same order, with the first law randomized per board. The three pretrained materials all occur. The scorer knows the segment boundaries and identities. The learner receives only observations and commands.

- The diagonal-only law comes from 089.
- A new lateral law moves a grain one cell horizontally with the command if that cell is free. It never drops.

Compare four learned slots, one overwriteable slot and the familiar-only selector. All have the same frozen tables and observation schedule. The one-slot learner uses the same error thresholds and count updates as the four-slot learner. The pretraining tables cannot be overwritten. Test their recognition and use after intervening novel segments.

### Separating recall from rapid relearning

Before seeing each outcome, lock the ordinary prediction. After observing it, rank the candidates by their errors. **Before writing counts**, query the winning table for the following step from the newly observed board and next external inputs. Keep this separate forecast for scoring, then run the ordinary update. Repeat on every eligible transition, independent of whether a law changed. No probe result is fed back into the learner. Score this prediction on the second transition of a returning material. The model has seen one transition under the returning law and had no opportunity to rewrite a table from it.

Separately tag the learned slot selected at the end of each first encounter for scoring. Count a pristine return only if the same learned slot is active after observing the first returned transition and there has been no intervening write to it, including on that transition. Reusing a slot number after replacing its contents earns no credit.

| Required check | Criterion |
|---|---|
| Initial learning | Motion IoU at least 0.80 on the last two steps of first encounters and supported gain over the familiar selector |
| Recall before a write | At least 0.80 motion IoU on the separate second-transition prediction with supported gains over both controls |
| Ordinary recall | At least 0.80 motion IoU on the ordinary second-transition prediction with supported gains over both controls |
| Retention | At least 90% of the 48 returns reuse the original learned slot without an intervening write |
| Familiar behavior | At least 0.90 motion IoU after the first transition of each familiar interval, with lower bound over the familiar selector above −0.01 |
| Stability | At most 1% false allocations on familiar steps |
| Activity | At least 5% interior movement overall |

Require all seven. Include first-transition surprises, the separate pre-write score for each new material, ordinary online performance, slot use, writes and false allocations. This tests recognition with one observation. It does not require predicting an unannounced switch in advance or running the whole sequence without feedback.

## Execution and scoring

| Study | Development pilot | Smoke | Reserved full | Online inputs |
|---|---:|---:|---:|---|
| 090 | 15200090 | 18999800 | 19000000 | Timing seed derived with stream 90001. Both sets use 84003/84004 and 86001/86002 |
| 091 | 15200091 | 19099800 | 19100000 | Online and transfer child seeds 91001/91002, each using 84003/84004 and 91003. Schedule 91004 |
| 092 | 15200092 | 19199800 | 19200000 | 84003/84004 for boards and interventions, 92001 for commands, 92002 for the hidden schedule |

Use the 081 pretraining seed 18100000, streams 75001 and 75005, on all three full runs. Derive each child with the first generated uint32 of NumPy SeedSequence([seed, stream]). Use the pinned project environment. The runner verifies the tests, CPU fingerprints, smoke projections, code and record linkage. Review reconstructs the comparisons and decisions from the saved counts, including whether memory writes obeyed the logged error policy. It does not repeat training or prove the minimum error independently from a saved frame trace.

Report per-board ratios before averaging and compare paired differences with one standard error (sample standard deviation divided by the square root of 24). For 091, one pair contributes one unit. Define gain so positive favors the candidate. A gain above two standard errors is supported, below minus two is adverse and otherwise inconclusive. A lower bound subtracts two standard errors. Use unrounded decisions and no multiplicity adjustment. Require exact integer agreement and absolute tolerance 1e-12 to replay derived statistics.

The separate job requests fix stage commands, resource limits and return paths. A scientific miss is a completed result. Report every required check and adverse result. Keep device times, CPU reference checks, observation processing and review distinct. The full scoring seeds are reserved for the owner's RTX 4090.
