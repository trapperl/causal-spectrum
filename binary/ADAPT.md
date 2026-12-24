# 087–089 · How should a model respond to uncertainty?

[Previous design](EXPAND.md) · [Runner](adapt_run.py) · [Job script](adapt_job.sh) · [CPU fingerprints](adapt-results/cpu.json) · [Compute protocol](../COMPUTE.md)

These studies use the same family of integer count tables in three different ways. They fit separate models. Floating point is used to evaluate scores and timings. No neural network, backpropagation or dense matrix multiplication is required for learning or forecasting.

| Study | What changes with evidence? | What the experiment supplies |
|---|---|---|
| [087](adapt_language.py) | How much a longer byte match contributes | Two context depths, an existing reader and a fixed rule for combining votes |
| [088](adapt_futures.py) | The estimated chance of changing materials over eight steps | A list of possible switch times, the starting odds, three learned laws and future external inputs |
| [089](adapt_novel.py) | The integer transition counts themselves | The opportunity to update, previously selected positions, visible boards and commands |

Use a separate scored run for each study. A later study does not depend on an earlier study passing. Published results for [085](../results/085-language-scale/report.md) and [086](../results/086-switching-physics/report.md) motivated the designs.

## 087 · When is a longer match worth trusting?

[Language experiment](adapt_language.py) · [Tables](expand_tables.py) · [Reader](expand_sample.py) · [Tests](test_adapt_language.py)

In 085 the twelve-byte model made more correct first guesses but assigned poorer probabilities to new passages. Test whether training support can resolve that tradeoff. Keep 085's expanded prose model and 083's reader fixed. Require an exact replay of the published table and raw vote hashes, both baseline predictions, and their losses within the stated tolerance.

Each prediction uses the preceding 256 real bytes within one file. From the same lookup get the six- and twelve-byte distributions, each with the same reader bonus applied before mixing. Let S and L denote those normalized distributions. Let n be the training frequency of the deepest exact match at depths 7–12, capped at 17. Use zero if there is no such match. The unshifted vote sum encodes this capped count because shrinkage is two and the rounding intervals are disjoint through the cap. Recover it from existing tables. The adaptive rule adds no learned parameters.

| Method | Probability assigned to each byte |
|---|---|
| Six | S |
| Twelve | L |
| Fixed blend | (3S + L) / 4 |
| Adaptive blend | (8S + kL) / (8 + k), with k = max(n − 1, 0) |

Use integer cross-products of the unnormalized votes and their row sums. The fixed and adaptive blends differ only in their weights. The confidence parameters are chosen in advance. A singleton has no influence beyond six bytes. At the cap, two thirds of the probability comes from L.

Train on 4,273,992 targets from 419 Markdown files. The reader uses the original samples from 083. The additional Python corpus is used only to reproduce 085's source checks and novelty labels. Open test files after fitting. No target byte or novelty label enters the weighting rule. Reuse 085's 24 reports (206,579 targets) and 22 JEPA documents (149,109 targets in 11 groups). This is a follow-up on an already examined benchmark. The unseen subset uses a 32-byte span ending **at** the target absent from every file in the largest 085 training set. This is a scoring diagnostic.

Use positive differences for reductions in bits per byte. Average reports equally. Average files within transfer groups before pairing the groups. For a pass require all four checks.

- Adaptive beats six and beats twelve on report loss, each by more than two paired standard errors.
- The lower bound for adaptive over six exceeds −0.02 bits per byte on unseen report targets.
- The same lower bound exceeds −0.02 on all transfer targets.

Report the comparison with the fixed blend independently. Only a supported gain there shows that using support improved on that fixed weight. Include first-guess accuracy, pooled loss, support distribution, unseen coverage, transfer, stored sizes and time for the extra lookup and mixing. These are next-byte tests with a real history. They do not measure coherent free writing.

## 088 · What if the law changes before the model can look again?

[Forecast experiment](adapt_futures.py) · [World](expand_switch.py) · [Tests](test_adapt_futures.py)

Use 24 new 128 × 128 boards with one calibration step followed by 128 steps. Use the same three familiar materials and minimum dwell of 16 steps as 086, with three hidden changes per board. One random command stream per board. The predictor receives scheduled commands, rain and drainage. It never receives material labels, the switch schedule or the scoring mask. Select the starting law by the smallest error on the last observed transition, with ties going to the lowest code.

For each of 16 disjoint blocks lock all eight steps before seeing any new board. Generate 17 paths from the current observation. One path keeps the inferred material. Each of the other 16 changes once at step 1 through 8 to one of two alternatives. Each path feeds its own predicted frames forward. The supplied path set covers an entire block under the minimum dwell constraint. It would miss two changes in the same block.

Count earlier blocks on this board in which the inferred law changed at least once. If c blocks changed out of b observed, allocate (1 + c) / (5 + b) of the probability to change. Divide it equally between the 16 switch paths. The equivalent integer weights are 1 + c for each switch path and 16 × (4 + b − c) for the stay path. Update counts only after the block's predictions are locked. The prior assigns one fifth to change.

Compare to 086's single commitment, its blind majority, equal weights across all 17 paths, a fixed one-fifth change probability and a three-path mixture with the same updated risk but changes only at step one. Compare exact CPU and CUDA outputs at every step and integer endpoint votes. Use each method's distribution over empty, grain and wall at step eight. A hard prediction assigns all mass to one outcome.

Score half the sum of squared probability errors across the three outcomes (normalized Brier score, lower is better). For a hard prediction this is one for an error and zero for a hit. Report hard accuracy too. The stay path can retain a majority even when the probabilities improve. Score all interior cells and the subset where the three true one-step updates from the observed seventh frame differ. That frame is for scoring only. Separate the 72 blocks containing a change and the 312 uninterrupted blocks. Pair within each of 24 boards after pooling eligible cells per board.

Require all of the following for a pass.

- Supported reductions in sensitive-cell Brier score against both single commitment and uniform paths overall.
- A supported reduction against single commitment on sensitive cells in disrupted blocks.
- A supported reduction against single commitment across the entire interior overall.
- A lower bound above −0.01 for the change in sensitive-cell accuracy against single commitment on uninterrupted blocks.

Report gains over the fixed prior and the three constant paths separately. Those comparisons measure the value of updating the risk estimate and allowing different switch times. Improving the probability score alone does not demonstrate anticipation of the actual switch.

## 089 · Can the model learn a fourth law from observations?

[Experiment and scorer](adapt_novel.py) · [Count updates and inference](adapt_law.py) · [Tests](test_adapt_novel.py)

Each of 24 independent episodes has one learning board and one new transfer board. The pretraining worlds have normal sliding, reversed sliding or vertical falls. The fourth material appears only at evaluation time. It moves diagonally down in the commanded direction whenever both the side and landing sites are empty. Otherwise it stays put, even with an open site directly below it. Updates are simultaneous. This rule is implemented only by the scorer.

All boards are 128 × 128, with visible boundaries, obstacles, rain and drainage. Each consecutive pair of commands contains one of each direction in random order. During the eight learning steps, the learner receives the current board with the external edits applied and a command. Lock the predicted next frame before computing the true transition. Use the observed interior to update after scoring. Each learner receives 15,624 cell examples per transition, or 124,992 in eight observations. Report both the number of observations and the number of examples.

The learner begins with 081's normal prediction. It reuses 081's ten selected inputs after removing the material code, with the supplied conversion to a wider board. Each episode has its own fresh counts. After the first observation use those counts for prediction, with the same shrinkage and integer prefix weighting as the earlier learner. Recompile after each observation. The dense counts take 1,417,176 bytes per learner during adaptation. The ten-input table takes 59,049 bytes to deploy, in addition to addressing information. The experiment supplies when to learn and when to freeze. It does not test autonomous detection of unfamiliarity, selecting new features or retaining old skills in the updated table.

Compare against all three controls.

- A learner with identical updates and the command input held at zero.
- A selector over 081's three frozen materials that keeps the material with the smallest error on the most recent learning transition.
- Persistence of the observed starting frame.

Freeze every learner and the selector before opening the transfer board. Verify their frozen state again at the end. Use eight one-step predictions with the real previous frames and a separate self-fed path committed in full before any transfer observation. Score the final transition of that eight-step path separately. No count or memory updates are permitted on transfer. All comparisons pair episodes, with one independently learned table per episode.

A cell is diagnostic of the new law if **all three** familiar simulators would produce a different answer from the true new law from that same frame and command. This mask never enters learning or inference. It puts the familiar-law selector at an inherent disadvantage. The command-masked control and motion across all interior cells are therefore essential. Motion IoU counts correctly predicted changes with both endpoints right, divided by the union of actual and predicted changes. Exclude the rim and the two externally edited rows from learning and scoring.

| Required check | Criterion |
|---|---|
| Learning | Over the last two learning steps, at least 80% accuracy on diagnostic cells, with supported gains over the first step and all three controls |
| Transfer | At least 80% diagnostic accuracy on the new board, with supported gains over all three controls |
| Movement | Transfer motion IoU at least 0.80, with supported gains over all three controls |
| Exposure | At least 5% of interior cell-steps active and at least 5% diagnostic on transfer |

All four checks are required. The transfer checks use one-step predictions. Publish the whole learning curve and the uncorrected eighth step even if they tell different stories.

## Execution and interpretation

Use the existing environment and one RTX 4090 job at a time. No new datasets or dependencies. The [runner](adapt_run.py) checks a development smoke profile against the CPU reference, estimates the full cost and reserves the scoring stage for CUDA. Smoke and pilot evaluation uses separate world seeds or files drawn from the language training pool. The old reader and the 081 model are fixed references. For both world studies, require a replay of 081's ten positions and model digest, with 128 training boards of side 64. Use seed 18100000, streams 75001 and 75005. These rebuilds supply the original learned model.

| Study | CPU pilot only | Smoke | Reserved full |
|---|---:|---:|---:|
| 087 | 15200087 | 18699800 | 18700000 |
| 088 | 15200088 | 18799800 | 18800000 |
| 089 | 15200089 | 18899800 | 18900000 |

Use exact CPU/CUDA agreement for integer comparisons. Higher accuracy and motion IoU are better. Lower loss and Brier scores are better. Define gain so positive favors the candidate. Use paired mean differences across the specified units with one standard error (sample standard deviation divided by the square root of the number of units). A supported gain exceeds two standard errors. A gain below minus two standard errors is adverse. A lower bound subtracts two standard errors. Use unrounded decisions with absolute tolerance 1e-12 for replay of derived statistics. These exploratory comparisons have no multiplicity correction.

Smoke fingerprints bind predictions and model records independently of timings. Review checks the linked smoke and full records and reconstructs comparisons and decisions from recorded counts. It does not rerun scoring. Record active votes separately from downstream transforms, rollouts or online updates. Include the time for CPU verification in whole-job figures. A failed scientific check is a result. An execution failure stops that request without a retry.
