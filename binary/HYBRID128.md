# 128 · One board designed by a trained observer

Can the observer from [126](../results/126-inquiry/report.md) use the [proof from 127](../results/127-anchor/math.md) to design a single observation, then predict the motion it still cannot deduce? This protocol freezes the comparisons before the 128 test streams open. [Compute procedure](../COMPUTE.md) · [Evaluator](hybrid128.py) · [Scoring](assess128.py)

## Why this test

The large spatial network beat the transformer on both 126 streams. On regional worlds it lost to the smaller spatial network by 0.0200 motion IoU. In the [numerical record](../results/126-inquiry/summary.json), the large active model got **1 of 4,096** regional one-step board pairs exactly right (rounded to 0.000 in the report), and **0 of 4,096** eight-step paths. A network trained on global pairings may benefit from seeing its evidence expressed in a familiar coordinate system.

This study uses the three original exports with no updates. Each method gets the same four initial 36-grain observations and one additional 36-grain observation with a single command. The 126 controls choose among the original eight candidates. Designed methods can build a board from scratch. They also receive a family of possible command relations and the deterministic movement law. Compare these systems at equal observation cost. Their prior knowledge, computation and action sets differ. Controls sharing an identical question isolate aspects of decoding.

## What is certain

Write the two direction bits at site i as xᵢ and xᵢ XOR mᵢ. Allow both constant masks and all cyclic bands of six rows or six columns on the 12 × 12 torus. Complementing a band shifts it by six, giving **26** distinct masks. Every learner using the [solver](algebra128.py) gets this same family. It receives no stream identifier, mask, material field, future board, command sequence or goal. The supplied family covers both benchmarks. Arbitrary regional boundaries remain outside the guarantee.

For an initially empty destination, at most two neighboring sources can propose entering it. Its arrival bit is therefore the parity of those proposals. Each proposal is a direction bit or its complement. For each occupied source a departure occurs exactly when the chosen destination was newly filled. If only one candidate filled, the departure or lack of it identifies the direction. If both candidates agree, the departure must match that common value. These checks are sufficient too. All arrivals and all remaining occupancies are then determined.

Each equation involves at most two base bits. The solver walks a graph of XOR constraints, representing unary constraints with a zero vertex and carrying the 26 candidate constants as packed bits. A contradiction removes a mask. A connected component away from zero has one free flip for each surviving mask. With F such components and M masks, the relaxed hypothesis class contains M × 2^F maps. This class ignores the generator's balance and spatial smoothness. A direction is certified only if pinned and identical under every surviving mask. A shared site observed on both axes constrains the pairing at that site, extending 127's witness idea to a varying mask.

For a consistent completion, clip proposed Bernoulli scores to [0.000001, 0.999999]. For each feasible mask, choose each free component's orientation to maximize the sum of selected log odds. Choose the best mask. Ties favor a zero bit at the lowest-index free root, then the first feasible mask (constant zero, constant one, row offsets, column offsets). This optimizes a factorized score. It does not estimate a calibrated posterior.

## Representing unfamiliar evidence

The **canonical** input expresses measurements with the same direction on both axes. Take each observed starting board and remove senders whose base bit is uncertified. Using only the surviving bits, apply the frozen [110 graph](../results/110-probes/summary.json) with the base bit on either axis. Recompute all collisions. No new observation is obtained from the simulator. The transformed transcript may contain fewer grains. Feed this transcript to the unchanged network, average its two probabilities per site, and use that average to score the base bit once. Give the second bit neutral weight 0.5. Complete the map under **all original constraints**, including those omitted from the representation. The direct projection control uses the original observations and both original output probabilities instead.

The untrained spatial control scores the base bit from its certified neighbors. Give each side neighbor two votes, each diagonal one, and add one vote for each binary value. Use the resulting fraction of positive votes and the same constrained completion. This provides a spatial guess even without learned weights.

## Designing a board

For each command, [enumerate](panel128.py) the 4,096 possible placements on a cyclic line. Each origin makes an edge joining its two possible destinations. Keep the 1,182 placements that form forests with at most one initially occupied vertex per component. The 127 theorem applies along either axis. The full board is a union of disjoint lines, so every placed direction is recoverable for every possible reply. This guarantee concerns the 36 measured directions. Other directions may remain unknown.

The count policy gives one point per placed direction still uncertain under that command. The weighted policy maximizes that count first. Among ties, it maximizes the sum of round(65,535 × 4p(1−p)) over those same placements, using the large model's canonical probability before the reply. The coefficient 2^22 for one count exceeds 36 × 65,535. Scores and their sums fit exactly in binary64. This objective can give credit to several linked bits and ignores uncertainty about the mask itself.

For each line and grain count keep the best admissible placement. Dynamic programming allocates exactly 36 grains over the 12 lines. Choose the better command. Ties favor smaller line codes (first site low), fewer grains in the latest differing line, then command zero. Every observation choice is frozen before any reply. Methods sharing a board share exactly one response. No decoder sees any other response.

## Comparisons

| Key | One question | Completion |
|---|---|---|
| large, small, transformer | Each model's original 126 active choice | Its raw probabilities thresholded at 0.5 |
| menu_projected | Original large choice | Direct large projection |
| menu_canonical | Original large choice | Canonical large |
| geometry | Designed by count | Untrained neighbor vote |
| count_large | Designed by count | Canonical large |
| **hybrid** | Designed with large variance as tiebreaker | Canonical large |
| same_neighbors | Hybrid's board | Untrained neighbor vote |
| same_raw, same_projected | Hybrid's board | Raw large, direct large projection |
| same_small, same_transformer | Hybrid's board | Canonical small, canonical transformer |

The last two models answer the large model's question. These comparisons test completion given the same evidence. Count versus weighted with the same large decoder tests the learned choice among maximal-count boards. Comparing canonical and direct projection tests the input transformation and probability pooling together.

## Decision and reproducibility

Use [126's generator and scorer](world126.py), NumPy 2.3.5, 64 worlds per batch and independent roots keyed by batch index. Practice roots 15800128 and 15800129 are for tests, smoke and timing. Reserve 22800000 (familiar) and 22800001 (regional) for one evaluation of indices 0–63, **4,096 worlds per stream**. The original seeds and weight fingerprints come from 126. Check all three exports against the exact [126 run](../results/126-inquiry/summary.json) before loading. All model calls use the 126 CUDA BF16 autocast and FP32 sigmoid. Discrete actions, algebra, graph execution and scoring use the CPU. No retraining, tuning or checkpoint selection.

Primary outcome is the mean per-world intersection over union of predicted and actual changes across both one-step counterfactuals. Use 126's zero for an empty union. **Pass only if hybrid beats large, small and geometry on each stream**, six gains each strictly above twice its paired sample standard error. Report the gain, standard error, adverse and inconclusive results. Comparisons are unadjusted. A missed criterion finishes the study. A false or lost certificate, unreadable designed grain or inconsistent constrained replay invalidates the run.

Report all other comparisons separately, including common-board transformer performance. Score full map accuracy, individual links, joint board pairs, exact self-fed eight-step paths, endpoint cells, exact goals, exact forecasts and reproduction of all observed boards. The planning test uses the same 16 words and dependent goal as 126. Count exact results before rounding. Omit Brier scores because the constrained outputs are hard assignments. Report certificate counts and remaining ambiguity per question. Distinguish an exact guessed map from a certified one. Evidence is paired across worlds with one trained initialization per network.

[Launcher](hybrid128_job.sh) · [Runner](run128.py) · [Export checks](frozen128.py). Require all 51 tests without skips on the 4090. The CPU signature covers both practice families. Tiny FP32 CPU/GPU logits must agree within 0.00002 absolute plus 0.0002 relative. A warmup precedes two complete timed practice batches. The projection uses the slower time × 128 batches × 1.30 plus 60 seconds. Stop if this exceeds the remaining internal budget. The wall limit is 1,500 seconds including preflight, with 60 seconds reserved for shutdown. The GPU allocator limit is 17 GiB and the host process guard is 12 GiB. Write only small aggregate records under runs/128-hybrid. The local exports stay private. Follow the immutable numbered request on the branch for execution.

For CPU checks without the exports, run the following from the repository root. The tiny PyTorch round trip skips on a NumPy-only machine.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_*128.py'
~~~
