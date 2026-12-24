# 129 · Can a model learn which experiment will improve a long forecast?

In [128](../results/128-hybrid/report.md) two policies measured almost the same number of directions. Using the large model to prioritize uncertain sites raised exact regional paths from 1,525 to 3,198 out of 4,096 with the same decoder. Can a network learn a better rule by seeing how those choices actually affect a forecast?

We train a decoder and then a separate question ranker. The ranker sees the result of every alternative during **supervision only**. On the test streams it must pick one question before the environment replies. The future starting scene and commands remain hidden until the completed map is frozen. The [code](train129.py) fixes the workload, seeds and comparisons before scoring.

## Larger, unfamiliar worlds

[World generator](world129.py) · [Observations and motion](motion129.py) · [CPU reference](reference129.py)

A 24 × 24 torus has 1,152 hidden direction bits. Command zero sends each grain one cell left or right. Command one sends it up or down. A single proposal to an initially empty site succeeds. The simulator supplies observations and scores. The forecaster applies a Boolean specialization of the 110 graph checked against its entire binary-state and proposal-count table.

Generate a base field from Gaussian noise by applying the periodic [1, 2, 1] filter along both axes for three, five or eight passes chosen uniformly. Threshold at the median. The first command uses that field. The second uses it XOR a fair global flip and a regional mask.

* **Training and familiar evaluation.** One quarter of worlds have no regional mask. The remainder use an independent smooth field generated in the same way.
* **Transfer.** Choose eight distinct seeds on the torus. Each site takes the color of its nearest seed by wrapped squared distance, with ties going to the earliest seed. The first four seeds have one color and the rest have the other. No such Voronoi world contributes gradients. A separate practice stream exercises this geometry in preflight.

The learner receives no enumeration of possible masks, boundary labels, stream identity, random seed or future task. The earlier 26-mask family would exclude many of these worlds. The supplied direction options, causal law, graph and admissible placements remain strong assumptions.

## Why every choice measures exactly 144 new directions

Start with two random calibration panels per command. In each line along the movement axis choose a fair coordinate parity, then six distinct positions of that parity uniformly from twelve. The 24 lines give 144 grains on each board.

For each line, the two possible destinations of a grain form an edge in the [127 graph](../results/127-anchor/math.md). All destinations have the other parity, so none is occupied. The six selected edges form a proper subset of a 12-edge cycle and therefore a forest. For a placed grain i let pᵢ be its positive-direction indicator, zero on unplaced sites, and let y be the observed result. Arrival at i−1 is the XOR of a negative proposal from i and a positive proposal from i−2. Hence pᵢ = (NOT yᵢ₋₁) XOR pᵢ₋₂. Six parallel passes recover every placed bit, even across the seam. Forecasts always preserve these certificates.

After two calibration panels per command at most 12 sites per line are known. Of the remaining 12 or more, at least six have the same parity. Thus **every candidate can use six previously unmeasured sites per line**. We verify the placement and every decoded direction. An incorrect reading or a repeated link invalidates the experiment.

## Giving all policies the same choices

[Board construction](menu129.py) · [Prediction and evaluation](experiment129.py)

Use the frozen decoder to obtain two probabilities per site after calibration. Round 4,096p to the nearest integer q, ties to even. Define integer uncertainty v as floor(q(4,096−q)/1,024), with zero at known links. For each command generate 16 proposals.

| Slots within command | Site utility |
|---|---|
| 0 | Zero, leaving only coverage and deterministic ties |
| 1 | The chosen command's uncertainty |
| 2 | The other command's uncertainty at this site |
| 3 | Sum of both |
| 4–15 | Chosen uncertainty plus floor(u × j / 32) |

Each u is a fresh integer from 0 through 4,095. The twelve j values are 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64 and 128. Give each unknown direction a bonus of 2²², larger than the maximum possible total utility for a board. Known directions earn zero. Take the best six sites of each parity in every line and keep the better parity. Ties prefer lower coordinates and then even parity. This exactly optimizes that utility within the line constraints. Integer comparisons use unique keys within each parity. Duplicate boards, if any, keep their original slots.

All arms share this bank of 32. Each sees four calibration replies, chooses once and gets only its own answer. All choices are committed before the first answer. The same decoder completes each map from its own evidence, forcing measured bits and thresholding other probabilities at 0.5 toward the positive axis.

| Policy | Choice |
|---|---|
| **Learned** | Highest predicted utility from the ranker |
| Variance | Maximum summed uncertainty over the measured command, adapting the 128 rule |
| Count | Most new readings. All tie, so this always gives slot 0 |
| Random | Uniform among the 32 slots |
| Horizontal, vertical | Use slot 1 or 17 respectively, the variance optimum on that axis |

Except for random, equal scores favor the first slot. The fixed-axis controls test whether the network is merely choosing the same axis everywhere. Count is a deterministic tie control. Variance is the strongest intended comparison. The model ranks a supplied set of possibilities. It cannot invent a placement outside this set.

## Two training stages

[Networks](network129.py) · [Training and checkpointing](train129.py) · [Resource limits](limits129.py)

Both networks start from fresh weights. They use the 126 toroidal residual blocks with neighbor shifts, a global average, layer normalization and a fourfold GELU expansion. This uses the architecture and observation principle from the earlier studies. No previous export is required.

| Stage | Parameters | Width × blocks | Updates | Worlds per update | Training worlds |
|---|---:|---|---:|---:|---:|
| Direction decoder | 39,381,122 | 640 × 12 | 8,192 | 64 | 524,288 |
| Question ranker | 6,576,001 | 320 × 8 | 24,576 | 16 | 393,216 |

1. **Complete an observed map.** Give the decoder two known flags and two measured positive-direction indicators per site. Alternate worlds with four observations and worlds with an extra random fifth panel. Minimize binary cross entropy on unmeasured links only, using synthetic ground truth as supervision. Save the final decoder, verify its digest and freeze it.
2. **Learn from alternative experiments.** Generate 32 questions in parallel from four observations. Simulate each answer and complete its map independently, in chunks of 64 maps. For each training world draw four fresh 144-grain starting boards uniformly over all subsets and four 16-command sequences of fair bits. All alternatives face the same four futures. Feed each forecast back into itself. Count cell mismatches at all 16 steps against the synthetic truth. This gives 12,582,912 counterfactual boards and 50,331,648 forecast trajectories across the ranking stage.
3. **Predict value before seeing an answer.** The ranker receives the four evidence channels, two prior probabilities and two channels marking the proposed grains by command. Two uncertainty features are derived from those inputs. A shared network scores each candidate separately by summing local outputs over its 144 proposed sites and dividing by 12. No slot index, answer, true map or future enters its inputs. The target is negative mean error across the four futures, centered within the world and divided by the larger of one and its population standard deviation across the 32 choices. Regress centered scores against those targets by mean squared error, plus 0.0001 times the squared mean score. Accumulate gradients in four groups of four complete worlds per update.

Use FP32 weights and AdamW moments with CUDA BF16 autocast. Betas are 0.9 and 0.95, epsilon 1e−8, weight decay 0.05 and global gradient norm cap 1. Warm up linearly over 256 decoder steps or 512 ranker steps to 0.00025 or 0.00015 respectively, then apply cosine decay to one tenth. Validate every 1,024 decoder steps on 256 worlds and every 2,048 ranker steps on 128 worlds. Retain final weights regardless of validation. Each stage has one initialization.

## Locked evaluation

After both exports are sealed and verified, evaluate 16,384 fresh worlds in each stream. For each world use a single unseen starting board and 16 commands. Score each of the 16 predicted boards against its corresponding truth. Primary error is the sum of wrong cells across steps, from 0 through 9,216. An early mistake can propagate. Lower is better.

For each control compute control errors minus learned errors for each paired world. **Pass only if the average reduction exceeds twice its paired sample standard error against variance, count and random on both streams.** Report all six decisions, adverse results, raw gains, uncertainty, wins, ties and losses. Report separately whether the relative reduction over variance is at least 1% on both streams and whether both fixed axes were beaten. No multiple-comparison adjustment. The unit is the world. This measures variability between worlds, with no estimate of variability between training runs.

The [scorer](assess129.py) also reports endpoint errors, exact full paths, first-step motion IoU (zero for empty union), link accuracy, new readings, fraction of vertical choices and agreement with the learned slot. A miss finishes the study. The difficulty, goals and scoring have changed since 128. Direct percentage comparisons to 128 would be misleading.

## Seeds, costs and recovery

| Stream | Root | Indices |
|---|---:|---|
| Practice, transfer practice | 15900129, 15900130 | Tests, integrity checks, timing |
| Decoder fit | 17900129 | 0–8,191 |
| Ranker fit | 17900130 | 0–24,575 |
| Validation | 19900129 | 0–3 decoder, 0–7 ranker |
| Familiar, transfer | 22900000, 22900001 | 0–1,023 each, 16 worlds per batch |

NumPy 2.3.5 uses [root, batch index, substream] as entropy. Substreams 0 through 5 give fields, calibration, private test future, four teaching futures, jitter and random choice respectively. Initialize decoder and ranker with 129011 and 129012. Add 100 only in smoke. The tiny parity network uses seed 129.

Use the [launcher](rank129_job.sh) under the [compute procedure](../COMPUTE.md). All 43 tests must pass without skips. Require the practice digest, exact agreement of NumPy and PyTorch CPU/CUDA for Boolean dynamics, readings, menus and rollout counts, and tiny FP32 neural agreement within absolute 0.00002 plus relative 0.0002. Run three warmup updates and twelve timed full-size updates per stage, one full validation per stage and four timed transfer practice batches. Estimate all remaining updates, validation and evaluation with 30% plus 600 seconds extra. Stop if this exceeds the available budget. No training time is padded.

The original 34,200-second ceiling includes tests, downtime and any explicitly directed continuation. The internal margin is 180 seconds. Save progress every 128 updates, checkpoint at least every 1,024 updates or after 15 minutes, and enforce a 25-minute checkpoint watchdog. Hold the shared GPU lock and cap the allocator at 17 GiB with at least 19 GiB free at launch. The host process guard is 12 GiB. Keep local artifacts under 20 GB and all public files together below 1 MiB. Optional device-wide GPU utilization samples every 128 updates depend on available telemetry. Report unavailable readings as such. Memory allocation does not measure utilization.

Keep both exports and the optimizer checkpoint on the 4090 machine. The ranker export identifies the exact decoder it used. Publish screened results only as directed by the numbered request. Report any stop without automatic retry.

## CPU check

Run these from the project root. A NumPy-only host skips Torch tests. The practice script uses an untrained neighbor decoder. It also prints an unattainable hindsight comparison that knows every reply and the future. No performance decision uses those numbers.

~~~sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m unittest discover -s binary -p 'test_*129.py'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python binary/reference129.py
~~~
