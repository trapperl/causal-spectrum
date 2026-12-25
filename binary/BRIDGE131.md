# 131 · Can the frozen decoder choose a better experiment with the forest rule?

[129 results](../results/129-rank/report.md) · [130 results](../results/130-forest/report.md) · [Placement proof](../results/130-forest/math.md) · [Evaluator](bridge131.py) · [Scoring](assess131.py)

In 129, learning to rank a menu of 32 questions reduced forecast errors by 0.95% over variance on familiar worlds and increased them by 0.35% on transfer. The ranker and variance rule chose the same axis in 16,380 of 16,384 transfer worlds. In 130, expanding the allowed placements helped a much smaller integer model. Those studies used different weights and test worlds.

**Hypothesis.** Keep the decoder from 129. Let it estimate uncertainty and let the 130 optimizer place grains on any line that guarantees an unambiguous reading. This should reduce 16-step forecast error relative to both existing 129 policies, the matched parity optimizer, and the 130 integer learner. No weights are updated, no checkpoint is selected and no extra observation is allowed.

## One question per world

Use the unchanged [129 generator](world129.py). A world has two direction bits at each of 24 × 24 sites. Four calibration panels, two per command, supply the initial evidence. Each policy independently commits to one command and a 144-grain board using only this evidence and its fixed model. All questions are fixed before any reply. Each one must reveal exactly 144 new directions, six per line. The measured sites must be unknown and the placement must pass the [readability test](read130.py) on every line.

For each question, the reader recovers directions from the board, command and reply, replaying the implied moves. Only the evaluator compares the readings with hidden labels. Each completion sees its own reply plus the four initial observations and keeps every measured bit. No policy receives the hidden pairing type, boundaries, future starting board or command sequence. The evaluator derives subgroups after the predictions.

For the 129 decoder clamp observed bits and quantize each remaining probability to q = round(4096 p), ties to even. The integer score of a site is floor(q(4096 − q)/1024). Use the [130 solver](forest130.py) to maximize the sum. The parity rule requires all six origins on each line to have the same parity. The full forest rule permits every universally readable six-grain placement. That includes some neighboring origins. Among equal line optima retain the parity solution if available, then prefer fewer neighboring pairs and lower coordinates. Ties between commands favor horizontal. The solver optimizes the stated score exactly. Whether that improves the forecast is an empirical question.

## Nine paired policies

| Policy | Select the question | Complete unknown directions |
|---|---|---|
| **hybrid** | 129 decoder uncertainty, full forest | 129 decoder |
| variance | Maximum variance over the original 129 menu | 129 decoder |
| learned | 129 ranker over that same menu | 129 decoder |
| parity | 129 decoder uncertainty, parity only | 129 decoder |
| table | 130 coupled integer uncertainty, full forest | 130 coupled integer table |
| table_board_neural | Reuse the table question and reply | 129 decoder |
| neural_board_table | Reuse the hybrid question and reply | 130 coupled integer table |
| vertical_parity | 129 decoder uncertainty, forced vertical, parity only | 129 decoder |
| vertical_forest | 129 decoder uncertainty, forced vertical, full forest | 129 decoder |

The [129 menu](menu129.py) includes each axis's parity optimum. The variance arm selects the first maximizing slot. Its score must equal the parity optimum, even when tie breaking selects a different board. The ranker receives the original unquantized decoder probabilities. Neither menu policy gets extra forest proposals. Within each world the hybrid score must be at least the parity score and the fixed vertical forest score. The fixed vertical forest must also weakly dominate fixed vertical parity in score. Stop on violations. Agreement counts compare actual boards **and** commands.

## What counts as a pass

Use a common private starting board with 144 grains and the same 16 commands for every policy in one world. The simulator uses the true map. The [110 graph](../results/110-probes/summary.json) runs on each completed map, feeding its own forecast into the next step. Sum cell disagreements across all 16 boards, 9,216 cell comparisons per world. A perfect path requires zero disagreements throughout.

For each control in **variance, learned, parity, table**, compute its error minus hybrid error in every world. Positive values favor the hybrid. Require a mean strictly greater than twice the paired sample standard error **for all four controls on both streams**. One miss completes the study with a negative decision. No pooling streams, multiplicity correction, optional stopping or switching endpoints. These comparisons estimate variation across worlds for one set of fitted weights.

For n pairs with sum S and sum of squares T, the exact check is S > 0 and (n−1)S² > 4(nT−S²). Save both sums, gains, standard errors, relative reductions, adverse differences and wins, ties and losses. Separately report whether all eight reductions reach 1%.

Secondary checks include the vertical-only contrast, first-step errors and misses, last-step errors, exact paths and maps, direction errors, measured counts, vertical frequency and board agreement. Report globally paired and varying worlds separately. All transfer worlds have varying pairings.

**Does the choice of board depend on which decoder uses it?** For the four forest combinations let E(X,Y) be a world's error when X chooses the board and Y completes the map. N denotes the neural model and T the table. Compare placement gains at a fixed decoder and completion gains on an identical reply. Also report the paired interaction

$$
[E(T,N) - E(N,N)] - [E(T,T) - E(N,T)].
$$

A positive interaction means switching to neural placement helps more with neural completion than with table completion. These diagnostics do not change the decision.

## Fixed streams and sources

Each batch has 32 worlds. Draw the hidden map, observation panels and private future on separate NumPy 2.3.5 streams seeded by [root, batch index, 0 through 2 respectively]. For menu noise use unchanged 129 code on [15900129, offset + batch index, 4]. Substream 5 produces an unused random slot. Menu indices are disjoint across streams.

| Stream | World root | Menu offset | Batches |
|---|---:|---:|---|
| Practice | 16100131 | 1310000 | Warmup 0, timing 1–3 |
| Transfer practice | 16100132 | 1311000 | Fingerprint 0, timing 1–3 |
| Familiar | 23100000 | 1312000 | 0–511 |
| Transfer | 23100001 | 1313000 | 0–511 |

Reserve the last two rows for one evaluation after preflight. Familiar worlds mix global and smoothly varying command relationships. Transfer uses irregular Voronoi regions. There are 16,384 worlds per final stream. The [runner](run131.py) saves a per-stream digest over the maps, initial readings, questions, replies, predictions, private futures and scores.

[The loader](frozen131.py) verifies the two final local 129 exports against the [published summary](../results/129-rank/summary.json) before deserializing with restricted weights-only loading. It checks architecture, training identity and ranker dependency. Use the frozen 39,381,122-parameter decoder and 6,576,001-parameter ranker in eval mode. CUDA uses BF16 autocast with FP32 sigmoid and a zero logit threshold for completion. The [5,724-byte table](../results/130-forest/model.u16) is verified separately. Placement, reading, table inference and rollouts run on CPU. Timing covers joint evaluation, with shared work across policies.

## Verification

The [launcher](bridge131_job.sh) requires 87 tests across 129–131, no skips, plus the input fingerprint, tiny FP32 CPU/CUDA checks with absolute tolerance 0.00002 and relative tolerance 0.0002, and exact motion, menu and trajectory checks. It runs one full warmup batch and times three practice batches of each type. Project 1,024 batches at the slower mean plus 30% and 60 seconds. Stop if that exceeds the remaining budget after reserving another 60 seconds. The hard limit is 1,680 seconds including preflight. See [the compute procedure](../COMPUTE.md).

For a CPU check from the project root, the new tests use practice inputs only.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_*131.py'
~~~

The [practice transcript](test_bridge131.py) uses a neighbor vote in place of the neural model and exercises all 32 menu slots. It checks the generator, blind choices, separate replies, control equivalence and self-fed trajectories. Two of the new tests require PyTorch. The full run requires the verified exports. Practice output is excluded from the decision.
