# 079–082 · What can the integer learner remember and reuse?

[Previous experiments](SCALE-UP.md) · [Runner](next_run.py) · [CPU checks](next-results/cpu.json) · [Run protocol](../COMPUTE.md)

The [learner](shared_tables.py) counts outcomes under groups of inputs. A matching group contributes integer votes, with more weight for longer keys. Training counts examples directly. Prediction adds votes and breaks ties toward the smallest byte. Each study fits its own tables. None requires a neural network, backpropagation or dense matrix multiplication. The code uses floating point for reporting, statistical checks and resource accounting. These runs do not benchmark cost against a neural network.

| Study | What the model learns | What the experiment supplies | Critical comparison |
|---|---|---|---|
| [079 · Byte memory](next_memory.py) | Which earlier bytes to copy and which positions to retain | A 256-byte history, equality tests and a fixed bonus formula | Simple suffix matching and the most recent 128 addresses |
| [080 · Vision](next_digits.py) | Which small patterns predict a digit | A sampling grid and four nearby positions per region | Same reads and votes with position-specific keys |
| [081 · Hidden material](next_hidden.py) | Next board under each of three materials | Training labels, one observation, a choice of plans and a goal | Forgetting or exchanging the material inferred from the observation |
| [082 · Long rollouts](next_long.py) | One local update from 64 × 64 training boards | New row width and command sequence | Keeping old offsets and copying the initial board |

## 079 · Can a learned read reach past the last six bytes?

Use [077's two manifests and split](scale_text.py). Training covers 3,567,005 targets in 294 files. Measure 163,853 next bytes in 20 previously used evaluation files. Give each prediction the previous 256 true bytes from its own file. This is teacher-forced prediction on project prose, with possible repeated passages. The separate recall challenge uses new random strings.

1. Rebuild 077's full sparse six-position model. Require the identical table and vote digests, 104,078 correct and 1.8497105503318705 pooled bits per byte.
2. Sample 16,384 training histories without replacement. Each of 256 possible copy addresses gets a 12-bit key. Bit j compares the bytes j places before the candidate and the query, for j from 1 to 12. Missing history yields zero. The training target says whether copying that candidate would have produced the next byte. Fit one table over 4,194,304 examples. Pick the highest positive-class score, preferring the most recent address in a tie.
3. Remove the table weight by shifting the score right ten bits and cap at 65,536. Subtract 16,384, floor at zero and multiply by 4/3 with integer truncation. Boost only the chosen byte by this fraction of total base votes, in units of 1/65,536. Compare against no boost, a source shifted by 128 positions modulo 256, and the longest contiguous suffix match up to 12 bytes. The last two use the learned reader's exact bonus, isolating address choice.
4. Train a second predictor on each new byte and its predecessor. The training label says whether its ending trigram recurs within the next 256 bytes in the file. Rank candidates by the predicted recurrence score and retain 128 addresses, preferring recent ties. The oldest has no in-window predecessor and ranks last. Compare against the latest 128 and a fixed random set of 128. All three use the same reader on eligible addresses. All still scan a raw 256-byte buffer. Report the CPU routing time and the two compiled int64 lookup arrays (557,056 bytes) separately from fitted storage. No claim of smaller working memory follows.
5. In each of 4,096 paired challenges, hide two distinct digits after two distinct six-letter keys followed by the same six bytes, “ code:”. Place one digit 129–244 bytes back and the other 16–96 bytes back. Ask for each by repeating its key and suffix. Both queries have the same final six bytes. Score the raw retrieved address and digit even when the bonus is zero. A fixed suffix rule can solve this by construction.

**Decision.** Report three gates independently. Require at least 80% both-correct retrieval and zero both-correct from the short window. Require supported reductions in bits per byte over both the base and wrong address. Require supported reductions for learned retention over both recent and random retention. All three gates are needed for an overall pass. Pair losses by file with equal file weights. Also report byte-weighted loss, accuracy, distant boosts and the comparison to longest suffix. An advantage over suffix matching requires separate evidence.

**Development observation.** On eight training-pool files the reader improved over the six-position base but lost to suffix matching on every file. Both retrieved 512/512 synthetic pairs. Learned retention found 11/512 pairs and trailed recent retention on text. Retain these controls and report losses even if other gates pass.

## 080 · Does sharing visual patterns help after a shift?

Use the original 60,000 binary MNIST images, without training augmentation. For each image take four 12 × 12 grids with stride two starting at row and column 1 or 3, zero-based. Each has 25 overlapping 4 × 4 patches at spacing two on the grid. Each region has a table predicting a digit from its 16 bits plus two bits. Shared tables set both extra bits to zero. Untied tables use the two grid offsets as the extra bits. Both process the same 240,000 rows and sum votes over the same four views. They sample 169 distinct image positions. Geometry comes from the harness.

Reproduce [073](../results/073-byte-digits/report.md) as a third reference with exact model, clean and right-one prediction digests. Freeze predictions for all 10,000 images in all eleven views before decoding test labels. Use clean images, four axial shifts at each of one and two pixels, and two opposing row shears. All transformations fill new pixels with zero. Two-pixel shifts align with the grid. Report single-pixel and shear results separately to expose dependence on that alignment.

**Decision.** Compare shared to untied. Require a supported accuracy gain averaged across the four two-pixel shifts, clean gain minus two standard errors above −3 percentage points, and strictly fewer stored bytes. Pair by original image. Also report all-eleven correctness, each view and comparisons to 073. A win over untied alone does not establish a new best MNIST score.

## 081 · Can one observation guide decisions after a reset?

Each episode has one hidden material across the entire board. Grains slide in the commanded direction, slide in the opposite direction or only fall vertically. Train on 128 boards at 64 × 64 under both commands and all three labeled materials. Select ten positions on matched normal transitions as in 075 and insert the material code fourth in the prefix order. Fit a single conditional table model on 3,145,728 rows.

For each of 48 new probe boards, compare one observed transition to the model's three forecasts under the same command. Keep the code with the fewest mismatched cells, ties to the smaller code. Reset to an independent starting board, identical across the three material conditions. Only the inferred byte survives. Test all eight three-bit plans with six steps per bit. Forecast 18 steps from the model's own previous frames. Count terminal grains in each of [078's two target regions](scale_sand.py). Lock choices before simulating any scored future.

Compare to known material, a cyclically exchanged memory byte and a blind predictor. The blind forecast uses a cellwise majority and its planner maximizes total predicted reward across materials. Report the mean over plans, the best plan in hindsight for each material and the best common plan in hindsight. Hindsight is scoring only.

**Decision.** Require at least 90% identification. On terminal cells where the true materials disagree, require at least 80% correct with supported gains over blind and exchanged memory. Require supported grain gains over blind, exchanged and uniform planning and at least 60% of the improvement available from uniform to hindsight best. Pair by board, averaging conditions and goals within it. All three gates must pass. This tests inference among three trained alternatives. Discovery of new laws remains open.

## 082 · Can the frozen rule run 128 steps on larger boards?

Rebuild [078](../results/078-sand-planning/report.md) once on 256 boards at 64 × 64. Demand identical learned positions and model digest. Query all 3¹⁰ input combinations through the model and store the winning bytes in a 59,049-byte table. This compiles the trained predictor without simulator labels. Compare CPU and CUDA byte for byte on the compiled forecasts, including intermediate steps.

Use 12 new starting boards each at 64, 128 and 256 pixels per side. Give each two opposite 128-step command sequences in four-step blocks. For each learned raster offset infer its nearest whole number of training rows and preserve the remaining column displacement at the new stride. This conversion uses known geometry. On both wider sizes, also feed the unmodified flat offsets. Include initial-frame persistence at all sizes. Freeze all predictions before running the reference simulator. Never correct predicted frames or repair mass.

**Decision.** Score the 256 × 256 case. Change IoU divides the number of correctly predicted changed cells by the union of actual and predicted changes from the start. Pool both branches and all steps within each board and then average boards. Require at least 0.80 overall, supported gains over both controls, at least 0.75 at step 128, at least 75% accuracy where the true command branches differ across the rollout, and final mean absolute grain-count error at most 10% of starting mass. Require every gate.

Report steps 1, 8, 32, 64 and 128, active fractions and exact transition IoU against the previous frame. The transition intersection requires both endpoints correct on a real change. When neither sequence changes, report it as undefined. Include the predetermined central 64 × 64 crops of board zero from both branches for inspection.

## Reproducibility

Use the [runner](next_run.py) and the individual pinned requests. Smoke and pilot are development only. Synthetic IDX data stand in for MNIST during development. The text development files come only from the old training pool. Each scored study gets one full run, including a CPU reference and independent CUDA fit and votes. Each smoke fingerprint covers table and vote digests, selection and task-specific outputs. Review checks linkage, counts and decisions from the saved records. It does not rerun training.

For paired gains, positive favors the proposed method. Use the sample standard deviation of paired differences divided by the square root of the number of independent units. Report gains above two standard errors as supported, below minus two as adverse and the rest as inconclusive. Use unrounded comparisons and absolute tolerance 1e-12 on recomputed statistics. No multiplicity adjustment. Publish individual gates and controls even on an overall failure. These are exploratory comparisons on fixed tasks.
