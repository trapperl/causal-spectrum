# Drawing repair · what the 79 pieces do

**The drawing policy uses the owner's mathematics.** [Visible questions and repeated conflicts](ink_repair.py) refine which surroundings matter. [Weighted contextual equivalence](effect_rows.py) preserves the distribution of complete pixel spellings at each measured leaf. The [generator](ink_draft.py) propagates common consequences, chooses a distinguishing question, branches and backs up on conflict. The [earlier drawing scores](../RESULTS-AUDIT.md) belong to other methods.

[Training and evaluation](ink_train.py) · [Approved design](../desk/153.md) · [Local export report](../desk/claude.md#answers) · [Run instructions](../COMPUTE.md)

## Review of the completed run

[Claude's report](../results/153-drawing-repair/report.md) · [Aggregate counts](../results/153-drawing-repair/summary.json) · [Pinned request](../requests/153-drawing-repair.md)

The CPU run trained on 20,480 sketches and covered each of 79 pieces on 1,280 development drawings. Summing the counts across all ten animals reproduces all five reported ink F1 ratios. The original piece settings had seen these development data. The comparisons concern this one split.

- **Refinement.** 60.9% ink F1 versus 13.6% with rearranged evidence and 0.1% with the shallow structure frozen. Training added 207,180 splits. Of these, 138 specifically reopened an earlier unanimous prediction after contrary observations. The larger count includes refinement of unresolved alternatives. This comparison also changes allowable depth. It cannot tell us how much those 138 contributed alone.
- **The 79 pieces and their roles.** All five arms use the same piece boundaries. Removing role questions gave 60.2%. Including the role questions changed ink predictions on 22,555 covered pieces. It recovered 19,061 previously missed ink pixels and lost 16,762 others. It introduced 7,258 false ink pixels and removed 5,623. The small net gain was positive in nine categories and negative for dogs. The 5.4% unconditional mode never sees the surroundings. No comparison with equally informed conditional counting was run.
- **Drawing from blank.** 95 complete solutions, five exhausted searches. No completed solution exactly matched a same-animal training page in the smaller training sample. The check excludes shifted copies, partial copies and most images used for the original dictionary. No recognition or quality conclusion follows.

## What enters the learner

- The two [local exports](ink_roles.py) contain the 79 original pieces and 705 joins. Claude reports training on positions 1400–71399 per animal with names, supplied merge thresholds and a role ceiling. The new learner never calls the old generator or a neural model. The 79 supports partition 784 pixels. Every child reference, support, alphabet dimension and training total is checked. If the files are absent there is no substitute.
- The exported first-stage merges were tentative. They have no general interchangeability certificate. A visible root role can serve as a binary question for a different piece. Each observed raw spelling remains available. Zero counts override 2,492 unsupported guesses in the original tables. A necessary unknown role at evaluation causes abstention.
- [Input](ink_bank.py) is the original ten local animal arrays. Per animal use the prior integer permutation seeded by class index 0–9, 2,048 training positions beginning at 1400 and 128 development positions beginning at 1000. Remove duplicate binary pages across the entire panel, giving training priority. The earlier dictionary covered the new training rows. Settings had already been compared on the development range. This is development evidence within ten familiar categories. Artist identity is unavailable.
- The numerical path uses byte threshold 100, integers, bit sets, counts, comparisons and products. NumPy reads arrays, permutes indices and packs thresholded bytes. The learner, drafts and scores use integer operations. No floating-point training or inference, gradients, derivative estimates, backpropagation, GPU framework or learned judge. Runtime diagnostics are external to the model.

## How an error changes future drawings

1. In each animal, for each piece, use only the first half of training pages to build a shallow provisional tree, with depth at most two. It may ask about other visible pieces or exposed pixels. It never uses a role derived from the hidden region. The original frozen dictionary predates this two-batch exercise, so this is a training trace.
2. Cover the piece in each later drawing. Record the proposed row, forced ink and forced paper before revealing its spelling. A coordinate is forced only if all retained spellings agree. Unresolved bits stay unknown. Keep one batch of predictions fixed through the reveals. At the batch update a conflicting observation withdraws the old certainty.
3. For a disputed output bit, separate pages by a candidate question. In each of two disjoint groups let a and b count pages answering no and yes. Let u and v be the corresponding counts with ink at the output. Compute the integer determinant **a v − b u**. A useful distinction must have the same nonzero sign in both groups. Where a previously unanimous bit was wrong, look for the distinction in two disjoint subsets of the later reveals. This limits the power of one exceptional page. It cannot eliminate coincidental matches.
4. Sum products of agreeing determinants and compare after normalization by the two combined bucket sizes using cross multiplication. This is an engineering rule to choose questions. It never picks ink by majority. Keep the target bit, direction and four supporting source indices. Search at most 20 nearby pixel questions, four distant ones and 12 neighboring role questions from at most six flags per root. When no single question passes, try conjunctions of the eight most separating available variables. This is a bounded adaptation of [feature invention from counterexamples](../research/bqp-cancellation-geometry/sudoku/invention.md). Maximum total depth is 11. A spurious single can hide a useful product.
5. Store the entire empirical distribution of the hidden spelling for each surviving context. Divide counts by their greatest common divisor and keep the individual totals. Equal normalized rows can share storage. This preserves that measured answer exactly. Its usefulness on another drawing needs testing. Rows with unresolved alternatives can be refined even when there was no wrong commitment.
6. For an original drawing start from the named animal and a blank constraint system. Each remaining option is a path through a tree plus an allowed piece spelling. Apply forced consequences across all 79 pieces and role flags. When agreement stalls, try a choice on a constrained piece. Among equally constrained pieces prefer a question separating many ordered pairs. Seeded integer sampling using normalized multiplicities orders the two branches. Backtrack on a contradiction. Check every complete page against all relations independently. A 4,096-trial budget results in a reported failure if exhausted. No tracing, nearest-page fallback, success-only resampling or hand selection. Sampling may still copy or generate poor drawings.

## What would count as a repair

The [scorer](ink_metrics.py) hides each of 79 pieces once per development drawing. The target's role is also suppressed. The same drawing contributes multiple masks. The spelling control chooses the most frequent whole piece per animal, breaking ties by the smaller bitmap. The frozen control keeps the initial tree and updates its rows with all observations. The scrambled control shifts whole outcomes within each training half, preserving their frequencies. A separate fit removes learned role questions but keeps the supports.

The main measure is **ink F1 = 2 TP / (2 TP + FP + FN)** with exact integer comparisons. An unanswered ink pixel is a miss. Empty backgrounds earn no ink credit. Report all masks and ink-bearing masks separately, coverage, wrong white, changed answers, ink gained and lost, and unknown roles. The prespecified repair threshold requires higher aggregate F1 than both frozen and scrambled, more than frozen on at least six animals, and changed ink predictions. Also report whether it beats simple counting and whether role questions improve it. A tie is insufficient.

Draft ten pages per class and arm from the revised, frozen and role-disabled memories. Keep every attempt, failed searches, exact training copies, best unshifted overlap and diversity. These checks do not establish that a human recognizes the result. Only aggregate counts and a sanitized report should leave the local machine.

## Verification

Use Python 3.12 with NumPy 2.3.5. From the repository root run

~~~sh
PYTHONPATH=binary python3 -B -m unittest binary.test_ink_repair binary.test_ink_bank binary.test_ink_metrics binary.test_ink_draft binary.test_ink_roles binary.test_ink_integration binary.test_effect_rows
~~~

The integration fixture is artificial. It tests the loader and the entire pipeline, including deterministic checkpoint replay, without claiming a result on animal drawings. The native command is `python3 -B -m binary.ink_train --help`. The pinned worker request supplies the revision, run locations and stopping conditions. The local memory file, witnesses, source pages, galleries and exports stay private.
