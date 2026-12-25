# 132 · Does a model ask better questions for itself?

[131 results](../results/131-bridge/report.md) · [Training](models132.py) · [Observation design](cross132.py) · [Paired analysis](assess132.py) · [Runner](train132.py)

In 131 the neural decoder and integer table worked best with their own designs on unfamiliar regions. Relative to a table-chosen observation, neural placement avoided 131.4 errors for the neural decoder yet added 54.7 for the table. The two systems also differed in architecture, arithmetic and training. In 132, five copies of the same decoder start from different weights. Does matching the identity of the designer to the interpreter still help?

## Five controlled fits

Train five [129 decoders](network129.py) from scratch sequentially on one 4090. Every decoder has 39,381,122 parameters, width 640 and 12 spatial blocks. Use m1 through m5 in increasing seed order, **132011, 132012, 132013, 132014, 132015**. All five see the same 524,288 training worlds in the same order. This controls the data while varying initialization. It gives 2,621,440 training presentations and five sets of final weights. There is one training corpus.

Use the [129 update](train129.py) for 8,192 steps of 64 worlds. Supply two calibration boards per command. Odd batch positions receive a fifth random observation. Compute binary cross entropy only on unknown directions. Use FP32 AdamW with BF16 autocast, gradient norm cap 1, betas (0.9, 0.95), weight decay 0.05 and epsilon 1e-8. The peak learning rate is 0.00025 after 256 warmup steps, followed by cosine decay to one tenth. Every 1,024 steps report unknown-direction accuracy on the same four validation batches. Keep all five final exports regardless of validation order. No ranker or prior neural weights are needed.

[The generator](world129.py) uses a 24 × 24 torus. A smooth binary field sets horizontal directions. Vertical directions share that field up to a global flip and an optional regional flip. Familiar cases include global and smooth regional relationships. The transfer stream uses eight Voronoi seeds with four per color. Only the evaluator has the actual fields, grouping and private futures.

| Stream | NumPy root | Batch indices and size |
|---|---:|---|
| Practice | 16200132 | Fingerprint and updates 0–14 × 64, evaluation 16–19 × 32, validation timing 20–23 × 64 |
| Transfer practice | 16200133 | Fingerprint 0 × 64, evaluation 17–19 × 32 |
| Common training | 18200132 | 0–8,191 × 64 |
| Validation | 20200132 | 0–3 × 64 |
| Familiar final | 23200000 | 0–511 × 32 |
| Transfer final | 23200001 | 0–511 × 32 |

Use NumPy 2.3.5 with independent [root, batch index, substream] draws for hidden maps (0), panels (1) and the future (2). All final choices are fixed before opening either final stream. After all five exports are sealed, verify sizes, full SHA-256 digests, step counts, seeds and identities, then reload strictly with restricted weights-only loading. Retain the original verified [130 table](../results/130-forest/model.u16) as a separate control.

## One additional observation per policy

All methods begin from the same four calibration replies. The [130 optimizer](forest130.py) maximizes the sum of integer uncertainty scores over universally readable placements. Given an estimated probability p, take q = round(4096 p) with ties to even, then score floor(q(4096 − q)/1024). An admissible question uses one command and exactly six grains per line, measuring 144 **new** directions. The forest solver admits adjacent origins when allowed by the [127 criterion and 130 proof](../results/130-forest/math.md). Five controls restrict placement to one parity per line.

Rows choose a question. Columns complete the direction map after that row's reply. Both axes use this fixed order.

| Index | Source | Design and completion |
|---|---|---|
| 1–5 | m1 through m5 | Each model uses its own uncertainty and classifies unknown signs at logit ≥ 0. |
| 6 | table | Coupled integer lookup with the 130 arithmetic and ties. |
| 7 | pool | Mean of the five clamped FP32 probabilities, accumulated in FP64. Quantize once for placement. Complete at mean ≥ 0.5. |

The 7 × 7 matrix contains the 25 neural pairs, all table and pool crossings, and both additional systems on their own boards. Append each neural decoder on its own parity-restricted board. This gives **54 policies and 12 questions** per world. Every policy sees exactly one additional reply. A board shared by seven columns is answered once. The pool spends more inference work but has the same observations. No parameter fitting is applied to the pool.

The evaluator fixes all questions before any replies. It checks the line certificates, counts and placement score bounds, then recovers directions with the [130 reader](read130.py). Each policy retains every known direction. The environment checks all readings against truth. The [110 graph](../results/110-probes/summary.json) forecasts 16 self-fed boards using the completed map. All policies face the same private start and commands. The simulator computes the truth separately. The endpoint is the sum of cell errors over all 16 steps, out of 9,216 comparisons per world.

## Primary test of model identity

For one world let E(i,j) be the total error with neural designer i and neural decoder j, using only the upper 5 × 5 matrix. Define

$$
D = \frac{1}{20}\sum_{i\ne j} E(i,j) - \frac{1}{5}\sum_i E(i,i).
$$

Both terms weight every designer and decoder equally. Any effect that depends additively on the row alone or the column alone cancels. A positive difference favors matching. The unit for the paired estimate is **one world**. The twenty mismatched cells are dependent observations.

Require both checks on **each** of the two streams, 16,384 fresh worlds per stream.

1. The mean D must exceed two paired standard errors. For integer differences 20D with sum S and sum of squares T, require S > 0 and (n−1)S² > 4(nT−S²). The stored scale converts the integer numerator back to errors per world.
2. Sum the neural matrices over worlds. Enumerate all 120 ways to assign the five decoder columns to the five designer rows, using one consistent assignment across the entire stream. At most six assignments may have total cost less than or equal to the true diagonal. Include the identity and all ties. The one-sided fraction is exact under the assumption that decoder labels are exchangeable relative to designer labels under the null. The matching itself was not randomized. Treat this as a conditional check on these five models.

A miss completes the experiment. Publish each check, absolute and relative effects, paired uncertainty, wins, ties and losses regardless of the decision. The number of worlds measures within-study precision. Five starts give a descriptive estimate of seed variability conditional on the shared data. A small or inconclusive advantage cannot establish equivalence.

## Secondary questions

- **Replication.** Does each diagonal beat its own matched parity version and the complete 130 table by more than two paired SE on both streams? Report the 20 comparisons individually and the all-pass flag.
- **Cooperation.** Compare the diagonal mean with pool/pool, pool design with each neural completer, and each neural design with pooled completion. Average within worlds. The pooling flag uses only pool/pool versus the diagonal mean on both streams at the same two-SE threshold.
- **131 interaction.** Average the five neural–table interactions within each world. For each i the contrast is E(table,i) + E(i,table) − E(i,i) − E(table,table). A positive value means neural placement helps neural completion more than table completion.
- **Diversity.** Report each decoder's gain over the other four designers, sample standard deviations across five starts, overlap of measured directions, and counts of identical questions. If the five questions largely coincide there is little scope for specialization.
- **Failure modes.** Report first and last step errors, first-step misses, direction accuracy, exact trajectories and maps, measured counts and vertical choices. Break out global and changing relationships after scoring. The transfer stream is entirely regional.

These diagnostics are unadjusted. They cannot rescue a failed primary test. The table, parity rule and pooling policy are fixed comparators. No post-test fallback or selection of favorable seeds enters the verdict.

## Compute and integrity

Use the [launcher](cross132_job.sh) and [compute procedure](../COMPUTE.md). Require all 118 tests in suites 129–132 with no skips, generator and table fingerprints, exact CPU/CUDA motion, menu and trajectory agreement, and tiny FP32 network agreement at absolute tolerance 0.00002 plus relative tolerance 0.0002. The practice stage uses disposable starts at each model seed plus 100. Warm up one decoder for three updates, time twelve updates and a full validation pass, then exercise all 54 policies with five full-sized models resident. Warm up one evaluation batch and time three batches on each practice stream. Use the slower mean for both test streams. Project all five fits, validation passes and evaluations with an extra 30% plus 600 seconds. Stop if this exceeds the remaining budget.

The original 34,200-second limit includes preflight and any permitted downtime. Keep a 180-second internal margin, one shared GPU lock, a 17 GiB allocator cap and a 12 GiB process guard. Write progress during training every 128 updates. Save model, optimizer and RNG state every 1,024 updates and evaluation scores every 64 batches, or at 15 minutes if sooner. The 25-minute guard stops overdue work. Record the per-stream digest of ordered batch digests, settings, timings, exports, resource peaks and available GPU utilization readings. On an explicitly authorized continuation verify the same checkout, clock, environment and saved state before resuming. Never replace a sealed export. Keep all weights and checkpoints local.

For practice-only checks from the repository root use the following command. PyTorch is required for the tiny fits and tensor reload tests.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_*132.py'
~~~
