# 159 · Matching the answers across grouping rules

[Reviewed design](../desk/159.md) · [Driver](distill159_run.py) · [Inputs](distill159_inputs.py) · [Grouping](distill159_roles.py) · [Prediction](distill159_deploy.py) · [Scoring](distill159_score.py)

A group is a set of eight-bit input patterns that all receive the same forecast. Each model learns a map, then discards the estimates it used to build the map. From the real training windows routed into each group, it counts each of the 16 possible hidden outcomes, adds one to each count and derives all six pair answers by summing. The goal is to see whether the way Protect groups the patterns improves prediction when the answer procedure is identical.

## What changes across maps

| Output key | How the map was learned |
|---|---|
| `protect`, `mean`, `ward` | Teacher profiles. Compare the largest question disagreement, the mean question disagreement and the increase in weighted squared imitation error. Only this choice changes. |
| `direct_protect`, `direct_mean`, `direct_ward` | Same rules with real outcome profiles smoothed per input pattern. The exact starting blocks compare the normalized smoothed rows. Only the raw observations carry over to the final answer table. |
| `greedy` | Minimize the immediate increase in total unrounded training Brier loss under the pooled count estimator. Allow negative increases. |
| `shuffle` | Permute Protect's group labels on supported patterns with seed 15803. Preserve the number of patterns per group. |
| `U`, `prior` | Uncompressed actual-count lookup and a single global distribution. These are references outside the eight-way contest. |

All eight competitors have a 256-byte route and 17 rows of 16 little-endian uint32 counts, including fallback. That is **1,344 payload bytes** plus the same 357 bytes of feature and format metadata. A short map gets unreachable padding. Its real group count is reported and any affected win is withheld. There is no teacher at inference. Reloaded predictors must agree with the in-memory lookup on both masked and perturbed inputs. The [158 inference harness](distill158_deploy.py) times feature extraction through all six answers in seven alternating passes after a warm-up.

## Order of operations

The local development command uses only artificial bytes and the public rehearsal summary. Use a fresh output directory.

~~~sh
python3 -B binary/distill159_run.py --mode smoke --out runs/159-development
~~~

1. Build the unchanged [158 data kernels](distill158_native.cpp) and the [159 paired resampler](distill159_boot.cpp) for one CPU thread. Check route relabeling, the two smoothing formulas, all 256 addresses, D-Mean and greedy against exhaustive small examples, bootstrap ranks, signed loss changes, budget and tie cases, and rejection of corrupt replay targets. An instrumented synthetic stream checks every read offset and size.
2. Process 4,096 artificial images. Use the original 158 fit and scoring routines on those images to generate a synthetic replay target. Run the full 159 sequence against it. Budget 18 times the measured four-rotation study plus one minute for the private pass. The pinned request also enforces a wall limit and memory cap.
3. Only `--mode staged` opens the original 158 membership manifest and the existing training cut. Validate saved components and representatives, fold sizes, assignment and window order against the 15801 and 15802 permutations. Refuse missing or mismatched inputs. Seek to allowed 4,096-byte fit records individually on an unbuffered file. The historical digest covers closed records too, so the driver checks its format without rehashing the cut. It checks the file's identity, size and modification metadata before and after the study. The exact replay is a separate consistency check. These checks cannot prove full-file byte identity.
4. **Replay first.** Fit on 0, 1, 2 and score fold 3. The 159 Protect table must reproduce 158's `fixed` scores in [rehearsal.json](../results/158-distillation/rehearsal.json), including each of six pair totals, overall and joint totals. Check both co-membership differences and both minimum supports. The old 800-byte serialization is irrelevant to score equality. Save, sync, reload and verify `private/replay.json`. A failed check stops the process. A precision warning is reported and changes no settings.
5. **Three main rotations.** Rebuild every fit from scratch. Each training window uses only the two other training folds as its teacher bank. A scoring fold never contributes observations to its own fit, including indirectly via the teacher. For each rotation, save the routed counts and seal the predictions. Finish freezing all three before extracting any main scoring outcomes. Verify each forecast file against its seal before use. Only then compute the three sets of paired scores and combine them in `private/summary.json`.

No model or teacher answer from 158 is loaded. The 3,431 old confirmation representatives, development and final photos remain closed. The 7,718 scored originals come from previously used training data. Describe this as an internal comparison. The replay is excluded from the main decision.

## How to read the results

- Use `scores` in the replay and each entry of `rotations`. Use `pooled` for the decision. Divide a pair or joint total by `windows × unit`. Divide means, gains, penalties, lower bounds and question contrasts by `den × unit` where `den` is 12 times the number of originals. Divide each entry of `fold_gains` by its own `fold_dens` entry times `unit`. The stored ranks order mean loss from low to high. Equal losses are ties.
- `gain` is rival loss minus Protect loss. Positive favors Protect. In `vs_direct` the candidate is D-Protect. In `protect_minus_control_by_question` positive means the candidate did worse. `damage_gain` compares the worst increases over U after pooling all six question totals by question.
- One original moves both windows and all ten models together. Each fold gets 42,000 draws with seed 15910 plus its index. Use the nonnegative part of the centered error at rank 41,650 for the two primary contrasts and 41,900 for the seven broader contrasts. Add the integer lower-bound numerators before dividing by the pooled denominator. This weights by original count and avoids treating overlapping training sets as independent. Bounds are approximate and conditional on fitted models.
- Both primary gains must reach 0.001 with lower bounds above zero. Only a primary pass unlocks the broader verdict. Report any contrary worst-question finding beside a mean win. Keep the six pair scores, 16-way loss and direction of each fold visible. No statistical claim about worst-question protection follows from the mean test.
- Report `min_support`, `min_witness_support` and `direct_min_witness_support` by rotation. The witness minima describe the smallest support at either endpoint of a recorded Protect merge. The certificates concern the profiles used to construct the map. The deployed counts can differ.

Return only screened aggregate reports. Keep all other outputs under the ignored run directory, including forecasts, witness records, memberships, tables and build products. The completion record is written only after all checks pass.
