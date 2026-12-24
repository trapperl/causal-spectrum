# 126 · One experiment in an unfamiliar world

**Can a model learn where its predictions are likely to be wrong, spend one observation there and make a better plan?** A second challenge is a world where the relation between commands changes halfway across the board. No training world has that property. Each model must reuse what it learned without a gradient update on the new world.

This is the RTX 4090 training protocol. The code commit fixes the design before training. The [compute procedure](../COMPUTE.md) requires a separate numbered request. Only a returned result can establish that training ran.

## What changes from 125

[125](../results/125-witness/report.md) verified when exact identification is possible. Here a single purchase leaves many links unknown. The model has to estimate those links from spatial patterns, calibration evidence and the relation between commands. The model predicts a probability for each link. The acquisition rule, two possible directions per command, wraparound geometry, search and [graph 110](../results/110-probes/report.md) are supplied. We never equate model confidence with a proof.

This is a new, supervised 12 × 12 benchmark. It does not replace the 48 × 48 CPU solver. It uses floating point for training, inference and acquisition, and integers for graph execution. It advances the [prediction, intervention and comparison questions](../GOALS.md). Integer-only learning and end-to-end CPU performance remain open.

## A single episode

1. Generate a balanced binary field with a random spatial correlation length. A grain at a site goes one cell left or right under command 0 and up or down under command 1. Only one proposal to a previously empty destination succeeds. A second material may reverse the effect of both commands. Neither the layout nor the command pairing is visible.
2. Supply four before/after transitions, two per command, each with 36 grains. The network sees 12 channels per cell. Eight encode those transitions and four reserve a pair of before/after channels per command for one optional reply. Unused channels are zero. No route, hidden label, future start, seed or goal is a network input.
3. Predict a Bernoulli probability for each of 288 links. Present eight possible interventions with 36 grains each, four per command. Select the probe before seeing any replies. Reveal exactly its response. Reuse the same weights with the two new channels filled. The network gets no training update in this episode.
4. Freeze the inferred directions at probability 0.5, with ties toward the positive axis. Route the proposals to graph 110. On a different starting board predict both commands separately and an eight-step self-fed trajectory. Also find a program for a reachable four-step goal. Enumerate all 16 words, take the least predicted cell error and break ties by smaller word. Execute the chosen word in the real synthetic world. The goal is generated with the first four commands of the trajectory, so these measurements are dependent.

The [generator and planner](world126.py) are separate from the [trainable models](network126.py). Each training target is the actual binary direction at each site under both commands. These dense labels come from the simulator during supervised training. Each would be observable with an isolated grain. The evaluation network receives observations only. All graph transitions use the fitted 110 table and estimated links. The simulator supplies calibration, replies and scores.

## Choosing a question

At site i the two possible destinations are one cell away in opposite directions. A landing cell that is empty and has no other possible sender certifies one bit from its arrival or nonarrival. The only possible rival is the site two steps away. For each candidate board q collect the origins with such a landing that were not already directly readable for that command. Call the set R(q).

For probabilities p from the first inference, score the board by

$$
S(q) = \sum_{i\in R(q)} p_i (1-p_i).
$$

For calibrated beliefs the summand is the expected squared error removed by reading one binary link exactly. The sum is a heuristic. It ignores correlations, indirect evidence, calibration errors and whether the learned decoder fully exploits a reply. Use the first maximizing board. Run all four policies for every network.

| Policy | Additional evidence |
|---|---|
| None | No question |
| Random | Uniformly chosen candidate, using a separate random stream |
| Coverage | Largest number of newly readable links |
| Active | Largest sum of predicted variances over those links |

The same geometry and acquisition code applies to every model. Coverage is the exact tie case of uniform uncertainty. Comparing active against coverage tests the value of learned beliefs. Comparing active against none confounds placement with the price of another board.

## Three models trained from scratch

| Model | Parameters | Blocks | Width | FP32 weights |
|---|---:|---:|---:|---:|
| Large spatial network | 102,876,034 | 16 | 896 | 392.4 MiB |
| Small spatial network | 7,100,546 | 6 | 384 | 27.1 MiB |
| Transformer | 99,353,858 | 14 | 768 | 379.0 MiB |

The spatial network moves eight groups of channels to the eight neighboring cells on the torus. Six sixteenths of the channels stay at their origin and two sixteenths carry a board-wide average. A normalized residual block mixes the result through a GELU feedforward layer of width 4d. There is no attention in this network. The transformer sees 144 tokens, learned positions, 12 attention heads, pre-normalization and the same expansion ratio. Neither model uses dropout. The spatial network has a built-in geometric prior. We do not match FLOPs, optimize each model separately or claim a universal transformer comparison.

### Fixed training schedule

* Train large, small and transformer serially on the same 8,192 minibatches of 64 worlds. Each sees 524,288 generated training examples once, or 150,994,944 binary targets. Half the examples have four observations, half include one random extra observation. Training uses no best-of-eight replies.
* Use binary cross entropy with logits over all sites and both commands. Use FP32 weights and AdamW moments, BF16 autocast, betas (0.9, 0.95), epsilon 1e-8, weight decay 0.05, global gradient norm cap 1. Warm up linearly for 256 steps to 0.00025, then cosine decay to 0.000025.
* Log 256 fixed validation worlds after 256, 512 and every 1,024 updates. Keep the final checkpoint regardless of validation scores. Export and fingerprint all three models before opening the held-out sets. One initialization per architecture leaves between-training variability unmeasured.
* Use [the runner](train126.py), [scoring](assess126.py) and [resource guards](limits126.py). Training seconds include generation and validation but exclude scheduled checkpoint writes. Report total elapsed time separately. Do not infer energy consumption from elapsed time.

| Stream | Root seed | Use |
|---|---:|---|
| Smoke | 15600126 | Tiny parity checks, full-size throughput, no retained training |
| Train | 17600126 | Index 0 through 8191 |
| Validation | 19600126 | Index 0 through 3 |
| Familiar | 22600000 | 4,096 fresh worlds, global relation preserved or reversed |
| Regional | 22600001 | 4,096 fresh worlds, relation reversed on one random half of the torus |

Use NumPy 2.3.5 generators keyed by root and minibatch index. Append 126901 for random questions. Initialize the small, transformer and large networks with 126011, 126012 and 126013 respectively. Smoke adds 100. Tiny parity models use 126. The regional case chooses a horizontal or vertical boundary and a cyclic offset, without labeling the boundary. The model can be wrong even if it reconstructs all directly observed movements.

## What constitutes a result

Primary measure is motion IoU over the two command counterfactuals. For each world, divide correctly predicted changed cells by cells changed in either truth or prediction, pooling the two commands. Score an empty union as zero. Average across worlds. Compare large active against large random, large none, large coverage, small active and transformer active separately on each test stream. A supported gain exceeds twice the paired sample standard error. Report adverse and inconclusive comparisons. No adjustment for multiple comparisons.

* Useful intervention requires supported gains over both random and none on both streams.
* Learned prioritization requires beating coverage on both streams.
* Added capacity and the transformer comparison each require beating the respective active model on both streams.
* The overall decision requires all ten gains. A miss is a finished result. No new training or post hoc selection.

Report link accuracy, Brier score, exact joint one-step boards, exact eight-step paths, endpoint cell accuracy, exact four-command goals and exact forecasts for the selected word. Lower Brier is better. No claim that planning improved follows from motion alone. These measures, including the goal test, are secondary.

## Launch and recovery

Use a clean checkout of the exact commit specified in the numbered request, existing environment and shared GPU lock. The [launcher](inquiry126_job.sh) requires the RTX 4090, BF16, at least 19 GiB free VRAM, a 17 GiB allocator limit and 12 GiB host peak guard. It requires 22 tests without skips, including PyTorch gradients, architecture counts and a resumed CPU optimizer step. No packages, data downloads, remote logs or external services are needed. CPU code tests all 486 directional neighborhoods against an independent reference and the original graph on tiled boards. Integer computations run on CPU only. Tiny FP32 GPU logits must match CPU within absolute 0.00002 plus relative 0.0002. Full BF16 training is not required to be bitwise reproducible.

The smoke stage checks the CPU input digest and runs all three full-size models for three warmup and twelve measured optimization steps each. Measure two entire evaluation minibatches after one warmup. For each network estimate 8,192 training steps and 168 evaluation batches. Add 30% and 600 seconds. Do not start training if this exceeds remaining time. The outer ceiling is 34,200 seconds with an internal 180-second stopping margin. Use the [project limits](../COMPUTE.md) of 20 GiB GPU, 16 GiB host, 20 GB local output and less than 1 MiB public output throughout.

Write progress every 128 updates, atomically checkpoint at validation points and at least every 15 minutes of normal processing. Stop on timeout, resource violation, nonfinite loss, invalid data, failed test or checkpoint error. A 25-minute checkpoint watchdog and the shell timeout provide additional guards. An interrupted job may be explicitly resumed with the same checkout and command plus `--resume` inside the original time budget, before any result is published. Never restart or retry automatically.

Keep `checkpoint.pt`, `large.pt`, `small.pt` and `transformer.pt` local under `runs/126-inquiry/`. The screened summary contains settings, versions, smoke rates, observed resources, training curves, weight digests and test contrasts. On interruption retain the last checkpoint and report the latest usable partial record. Return no raw data, user paths, credentials or weights.

## Using the trained model

After a successful run, use the same checkout and local exports for an unscored CPU demonstration. The [demo](play126.py) displays the chosen panel, both plans and their realized errors. Change the example number to see a different world. The CPU demo runs FP32 on a separate stream. It is outside the formal BF16 score.

~~~sh
.venv/bin/python binary/play126.py --model large --example 0
~~~
