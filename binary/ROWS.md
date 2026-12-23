# 008 · Which spreadsheet rows can the learner trust?

A rule can be wrong on one row and useful on the other 63. In [005](../results/005-spreadsheet/summary.json), directed practice on goals 2–8 gave 74.29% exact sheets and 95.97% accuracy on unseen rows. In [006](../results/006-knowledge-limits/report.md) and [007](../results/007-calibration/report.md), a single error was enough to invalidate a formula. In 007 the checked policy answered just 275 of 32,768 clean familiar sheets. Can the learner locate its uncertainty within a sheet?

[Search](row_search.py) · [Risk and stopping](row_policy.py) · [Audit](row_experiment.py) · [Runner](row_run.py) · [Replay](row_verify.py)

## What counts as success

At each prefix the learner may buy another question or stop. At a stop it can give the entire leading recipe, return values for a subset of the 16 hidden rows, or decline everything. It always uses one internally consistent recipe. There is no credit for copying demonstrations or purchased rows. We still audit a full submission on all 64 inputs.

Let $w$ be the number of wrong answers on the 16 hidden rows, $d$ the number declined and $q$ the number of questions. The primary cost per sheet is

$$L=q+(100w+30d)/16.$$

Each question costs one point for the sheet. The hidden set is fixed before any questions. A full submission answers all 16 rows. The separate exact audit charges $q+100$ for any incorrect full submission, $q$ for an exact one, and $q+30$ for every partial or empty answer. Compare the two audits separately. A low row cost does not certify a working formula.

The primary paired gain is whole-sheet cost minus selective cost, in `paired["all/local-whole"]["cost"]`. A second requirement is fewer errors at the same expected coverage, in `paired["matched/local-whole"]["wrong"]`. Require **both** gains above two block standard errors to support the claim. A gain below minus two errors is adverse on that measure. Otherwise leave that measure inconclusive. Report the matched random comparison too. These are decision rules for this simulation. All other contrasts are exploratory.

## Evidence and decisions

We reuse [007's generator and disjoint operation families](TRUST.md). There are 16 demonstrations, 32 additional accessible rows, at most eight distinct questions and 16 rows that cannot be queried. Demonstrations, readings and priorities are fixed within a task. The evaluator can generate every prefix in advance. Each action sees only its own prefix. Clean tables and family labels are absent from deployment.

The [library](bound_bank.py) represents 25,711 distinct behaviors. Every recipe with the same complete output table shares one vote. The first minimum-mismatch behavior proposes every value at a prefix. For each unasked accessible input, the $N$ tied leaders split into counts $n_v$ by answer. Ask where $N^2-\sum_v n_v^2$ is largest. This counts ordered pairs a question would separate, or $N^2$ times Gini impurity. Priorities break ties. No hidden response helps choose the question.

For a proposed row we measure the fraction supporting its answer among tied leaders and among behaviors within one additional mismatch. Agreement is evidence whose reliability has to be learned. Unanimity can coexist with an operation missing from the library.

### A context calculation

Use the [context incidence construction](../docs/context.md) with events $e=(\text{row},\text{value})$ and distinct behaviors $f$. Let $M_{ef}=1$ when $f$ realizes event $e$, and $D_{ee}=\sum_f M_{ef}$. For nonempty events use

$$K=D^{-1}MM^\top.$$

For any fixed target row the four entries of $K$ sum to one in each supported source row. The entry $K_{e,e'}$ is the fraction of behaviors satisfying $e$ that also satisfy $e'$. Each behavior realizes 64 events, so $K/64$ is the two-step event-to-behavior-to-event walk. On supported events it is similar to the symmetric normalized Gram matrix. We count intersections directly with packed bits, avoiding spectral truncation. Empty events supply uniform votes. Average the conditional support for the proposed value across the observed events. This feature measures pairwise compatibility. It need not equal the conditional probability given all observations. The `no_geometry` control removes just this feature and retrains.

### Calibrate, then decide

Fit separate empirical error tables at each question count on practice workbooks. Start with one pseudo-error and one pseudo-success. Refine by minimum mismatch count capped at four, leader and near-leader vote fractions (fifths, plus unanimity), original versus extended tier, unique leader, then context support with cuts at 0.25, 0.375 and 0.5. For a bin with $m$ errors among $n$ rows, shrink toward the parent rate $p$ using $(m+48p)/(n+48)$. Rates use integer basis points. This pooling does not make the 16 rows independent samples.

Let $p_i$ be the estimated error probability on row $i$. Answer if $p_i\le 0.30$. The whole-sheet policy applies the same threshold to the mean risk. With accurate probabilities, the best expected terminal loss at a common prefix obeys

$$
\frac{1}{16}\sum_i\min(100p_i,30)
\;\le\;\min\left(100\overline p,30\right).
$$

This follows from concavity. The inequality is strict when risks lie on both sides of the threshold. Estimates can be wrong and the policies can stop at different times, so the observed advantage must still be tested.

On separate development books learn when to continue by backward induction, independently for each adaptive policy. Group sheets by expected terminal cost in five-point bands, availability of a question that separates leaders, and fit errors capped at three. Compare stopping against one paid question plus the realized cost of subsequent decisions. Smooth the mean saving toward its cost band with eight workbooks of weight. Stop on ties. Fixed policies minimize development cost over zero to eight questions. Freeze everything before test.

## Controls and diagnostics

| Policy | Decision |
|---|---|
| local | Calibrated row decisions with learned stopping |
| whole | Same risk estimates, one decision for the sheet and separately learned stopping on the same row loss |
| random | Same recipe, stop and number answered as local on every sheet, with a uniform random subset |
| agreement | Accept where at least 70% of tied best behaviors support the first winner, with a development-selected fixed budget |
| always | Submit the winner with a development-selected fixed budget |
| decline | Decline immediately |
| no_geometry | Retrain local without the context calculation |
| local_fixed, whole_fixed | Same risk estimates and respective decision rules with separately selected fixed budgets |

Two additional diagnostics **fix the local stop and prediction on every sheet**. They remove variation in exploration and coverage.

- For $k$ selected rows and $e$ potential errors on a sheet, a uniform subset would make $ke/16$ mistakes in expectation. Report this analytic comparison alongside the sampled random mask.
- Rank sheets within a test block by mean predicted risk and submit the lowest-risk sheets until the local answer count is matched in expectation. Give the tied boundary a common inclusion probability. No label affects the ranking, cutoff or tie probabilities. This is a batch comparison, separate from the deployable whole-sheet policy.

The summary retains exact fractions per block. Matched gains use expected mistakes per possible hidden row, with expected counts rounded to one millionth for the block calculation. The `matched` section also gives accuracies among answers. Calibration counts all proposed values at the local stop, including declined ones. Divide the total squared error by the row count and $10^8$ for the Brier score.

**Indistinguishable twins.** Paired truths differ on hidden rows and agree throughout all accessible evidence. As in the [identical-input bound](../docs/quantum.md#r178), the actions must coincide. On each accepted differing row at least one member must be wrong. A third value can be wrong for both. If the pair differs on $d$ rows and accepts $u$ of those, the pair's average terminal cost is at least $(30d+20u)/16$. The program checks this error constraint and reports agreeing and differing rows separately. A single-row exception elsewhere in the test can instead fall in a demonstration, a question, or an unobserved row.

Report coverage, correct and wrong rows, accuracy among answers, fraction of sheets with any answered error, questions, full/partial/empty actions and both exact-formula measures. In `totals`, `loss16` is 16 times accumulated row cost. `exact` counts correct full submissions. `candidate_exact` checks the underlying winner even on declined sheets. Questions and formula cost use ordinary points. Positive paired gains favor the first policy, with lower cost, errors and questions or higher coverage and exact yield.

## CPU checks before the GPU run

Two [development pilots](row-results/pilot.json) at bases 998100 and 998200 each used 256 workbooks per condition. They covered 5,120 test sheets and 81,920 hidden rows in total.

| Policy | Cost | Answered rows | Accuracy on answers | Mean questions |
|---|---:|---:|---:|---:|
| Local | 13.29 | 76.29% | 94.07% | 1.65 |
| Whole | 14.99 | 77.89% | 91.39% | 1.65 |
| Random | 16.57 | 76.29% | 89.77% | 1.65 |
| Agreement | 15.75 | 84.90% | 88.56% | 1.50 |
| Without context feature | 13.25 | 76.52% | 94.03% | 1.63 |

At matched coverage, local made 3,708 mistakes against 5,271.5 expected for whole sheets and 6,370.8125 for random rows. The context feature showed no clear benefit. Full submissions by local were exact only 57.55% of the time. On the original exact audit local cost 36.69 against 30 for declining. Two pilots establish neither replication nor safety. The earlier exploratory seed 897320 and all pilot seeds are outside the final run.

## Reproducibility

Run from the repository root in a fresh output directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_row*.py' -v
python binary/row_run.py --profile pilot --stage smoke --out runs/008-demo
python binary/row_run.py --profile pilot --stage full --out runs/008-demo
python binary/row_verify.py --summary runs/008-demo/summary.json --indices 0 1
~~~

Only the CUDA-specific test may skip on CPU. The [smoke reference](row-results/cpu.json) covers four workbooks per condition at 999800. It checks 56,112 integer entries, including hidden input IDs. The CUDA backend computes exact binary dot products and promotes pair counts to int64 before squaring. The timing block uses 999900. Throughput is reported per condition and across all 28 condition groups.

Production uses 128 independent blocks of 256 workbooks per condition. Block $j$ uses $1{,}000{,}000+100j$ for training, plus 10 for development and plus 20 for test. Training and development each have nine conditions. Test includes ten, with held-out average, median and modular difference. There are 327,680 test sheets. The paired standard errors use whole retrained blocks, keeping rows, twins and policies together.

After publication, use the pinned code and a local copy of the public summary. Choose replay indices after seeing the commit. The verifier checks all 45 score-column sums and the ordered digest list, then rebuilds the sampled blocks on CPU.

~~~sh
python binary/row_verify.py --summary results/008-selective-rows/summary.json --sample 4
~~~
