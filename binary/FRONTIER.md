# 083–084 · Confidence and continuous motion

[Previous design](NEXT.md) · [Runner](frontier_run.py) · [Development checks](frontier-results/cpu.json) · [Compute protocol](../COMPUTE.md)

These two tests keep the [integer tables](shared_tables.py) and change different parts of the experiment. In 083 we change how a reader ranks evidence and separately give it more training examples. In 084 we freeze the conditional model from 081 and change the world in which it must plan. The two models have independent parameters. Neither uses neural training, backpropagation or dense matrix multiplication.

## 083 · Does accounting for evidence improve retrieval?

[Code](frontier_confidence.py) · [079 results](../results/079-integer-memory/report.md)

079 failed its retention test. A separate problem appeared in the full reader. It got both queries wrong in exactly 135 of 4,096 synthetic pairs. In those pairs the keys shared their first letter and differed in the next five, followed by the same six-byte suffix. The partial match outranked a perfect match.

| Matching pattern | Training copies correct | 079 rank before quantization | Conservative rank |
|---|---:|---:|---:|
| Partial, pattern 2111 | 13 of 14 | 0.81250 | 0.67902 |
| Exact, pattern 4095 | 266 of 326 | 0.81098 | 0.76927 |

The old group score is `floor(65536 h / (n + 2))` for h hits in n observations. The common prior and width factor have no effect on the ranking. The candidate score is the lower Wilson score with z = 2. Solving the lower root of `(h − n p)² = 4 n p (1 − p)` gives

$$
L(h,n)=\frac{h+2-2\sqrt{1+h(n-h)/n}}{n+4}.
$$

Use zero for an unseen pattern. Store the floor of 65,536 times L using an integer square root with the subtracted term rounded up. Testing uses a high-precision reference. The score penalizes uncertain high rates. Training windows overlap and a query creates 256 dependent candidates, so use it for ranking only. It gives no coverage guarantee for these data.

### Keep retrieval, evidence and retention separate

Rebuild the original sparse predictor on 3,567,005 next bytes across 294 files, within file boundaries. Restore 079's reader and writer, including the exact model and vote digests, original replay predictions and loss checks. With the true 256-byte history available, the reader scores 256 possible copy locations by a 12-bit key. Bit j compares bytes j positions before the query and the candidate. Unavailable comparisons are zero. All ties prefer the latest location. The boost size for **every reader variant** comes from 079's original winning score on that query. Only the chosen address changes.

| Variant | Address rule |
|---|---|
| base | Six-byte predictor without a boost |
| read, wilson | Same 16,384 sampled histories and 4,194,304 candidate rows. Use 079 rank or lower score |
| exact | Prefer a full 12-byte match when available, otherwise use read |
| suffix | Longest contiguous match up to 12 bytes |
| read4, wilson4 | Same two rankings on a nested 65,536-history sample, 16,777,216 candidate rows |

Use 17900000 and stream 79001 for the original sample. Add 49,152 distinct histories without replacement from its complement using stream 83001 and the new study seed. Both sizes have 4,096 possible key patterns and the same training corpus. This tests the effect of denser evidence. It does not expand the context or the possible key set. Compare model storage, nonempty keys, fit time, peak memory, CPU routing and prediction time. The confidence computation and address scan run on CPU. Integer vote tables are fitted and checked on CPU and CUDA. The extra rank arrays are working storage beyond the fitted model bytes.

Separately rank addresses for retention with 079's byte and byte-pair predictors of recurrence within 256 bytes. Compare original ranks (keep) to their lower scores with the same 1 and 2 group weights (safe_keep). Compare each against the latest 128 or fixed random 128 positions. The random control uses 079's stream 79003. All four use the original reader and its selected-address bonus on the 128 eligible positions. All retain the backing window. A retrieval gain alone cannot establish that retention was fixed.

### Evaluation and decisions

- Replay 079's 4,096 original pairs and vote checks only as a diagnostic. Require the original 3,961 both-correct and perfect suffix control on those pairs. The already observed defect motivated this study.
- Generate 4,096 fresh pairs with the new seed and stream 79002. Both queries have the same last six bytes but different answers. Use the same pairs again with one randomly selected query letter replaced by a question mark (stream 83002). The stored keys are unchanged. Score both addresses correct per pair before applying any boost. Report all readers, including the two fixed rules.
- Reproduce the old 20 evaluation files (163,853 targets) separately. Evaluate transfer on all 22 Markdown files directly in the repository's jepa directory at the 079–082 results commit (149,109 targets). Pin lengths and Git blob IDs. The old manifests exclude these files. Reject duplicate documents. Read test files only after training. Each raw-byte prediction uses true preceding bytes and no target access. Calculate gains in bits per byte with positive values favoring the candidate. Average paired file losses within each of 11 report/protocol groups, then weight the groups equally. Pair README with PROTOCOL and align the abbreviated ASSOC, COUNT and STOP protocol names with their reports. Also give pooled byte-weighted loss and accuracy. These documents come from the same project and may share phrasing.
- **Primary pass** requires at least 99% both-correct on fresh clean pairs and a supported gain over read, a lower gain bound above −2 percentage points versus read on masked pairs, and supported loss reductions over read and base on new text. A masked pass alone only limits regression. Report absolute performance.
- **Separate outcomes** require supported new-text gains for each claim. Test wilson against suffix, wilson4 against wilson and safe_keep against all of keep, recent and random. Report the exact-first control and all losses even if the main test passes.

The development pilot retrieved 512/512 unmasked pairs with both ordinary and conservative ranks. On masked keys they scored only 19 and 6 pairs, while suffix scored 417. The fixed heuristic is a serious competitor. The pilot uses the earlier training pool and separate seeds.

## 084 · Can a remembered material guide sustained motion and plans?

[Code](frontier_flow.py) · [081 results](../results/081-hidden-material/report.md) · [082 results](../results/082-long-sand/report.md)

082 predicted the settled pile well but only 1.34% of cells were moving at step 128 on its widest boards. Its final transition score there was 0.665. This experiment keeps sand flowing. It changes the distribution of scenes and the evaluation window, so compare methods within 084.

1. Rebuild the labeled 081 model from 128 training boards at 64 × 64, both commands and three laws. Require the same ten selected positions and model digest. Compile all 3¹¹ ternary inputs through the model to 177,147 predicted bytes. The supplied row-width conversion from 082 maps the learned positions to 128 × 128 boards.
2. On a separate 64 × 64 probe, observe one transition and choose the least-mismatching forecast among normal sliding, reversed sliding and vertical-only motion. Only this inferred material byte survives the visible reset. The candidates are supplied and the law is fixed within an episode.
3. Use 24 new boards, each matched across all three materials and four plans. Initial grain probability is 1/8, interior obstacle probability 1/200, with a solid rim. At each step inject grains at preselected sites in row 1 with probability 1/8 per interior column and clear row 126. Use the same predetermined events across conditions, applying each to that path's own state. There are no other edits or corrections.
4. Predict the four two-command plans 00, 11, 01 and 10 for 64 steps per command. CPU and CUDA must match on all 603,979,776 forecast cells, including every intermediate step. For each of two targets pick the plan with the most predicted terminal grains. Targets are rows [48,112) and columns [16,40) or [88,112), zero based. Lock plans, frames and choices before simulating any scored future.
5. Score the inferred material against the true code, cyclically exchanged memories and a blind predictor. The blind predictor takes the modal cell over the three forecasts for motion and pools predicted rewards across the three codes for planning. Also report mean return over plans and the hindsight best as references.

Both endpoints of a transition must be correct to count a match. Divide matches by the union of true and predicted changes. Exclude the rim and both edited rows from movement, activity and terminal accuracy. Pool transition counts over plans, materials and the steps of a quarter within a board. Pair all gains by the 24 independent starting boards. Record each path's actual grain additions and removals, which depend on its own existing occupancy. Check exact mass conservation on the simulator. Predictions receive no mass repair.

| Gate | Requirement |
|---|---|
| Identification | At least 90% right after one observed step |
| Activity | At least 5% of interior cells change on average in every quarter |
| Late motion | At least 0.70 transition IoU during steps 97–128 with supported gains over blind and exchanged |
| Terminal prediction | At least 80% correct where true materials differ and supported gains over blind and exchanged |
| Planning | Supported gains over blind, exchanged and mean return, with at least 60% of the available mean-to-oracle gain |
| Mass | Mean absolute final count error and mean absolute imbalance against own net edits each at most 10% of final true mass |

All six are required. Report quarterly activity by material, all movement scores and effects, confusion, grains, absolute reward differences and both mass errors. A four-board development check with 32 training boards and a distinct seed retained 22% interior activity in its final quarter. This checks the forcing design only.

## Run and review

Use the separate pinned requests. Smoke and pilot are development profiles. Score once per study with the existing CUDA environment. Smoke requires matching the [CPU fingerprints](frontier-results/cpu.json). The runner records versions, peak resources, timings, tables, votes, prediction hashes and outcome counts. Review checks the record linkage and recomputes the reported decisions. Integer counts and predictions must match exactly. Use absolute tolerance 1e-12 for derived statistics.

Report paired gains with one standard error, computed as the sample standard deviation of the unit differences divided by the square root of the number of units. A gain above two standard errors is supported, below minus two is adverse, otherwise inconclusive. The lower bound subtracts two standard errors. Use unrounded comparisons and no multiplicity correction. Treat the results as exploratory.
