# 166 · Withhold an answer only when the evidence warrants it

[Reviewed design](../../../desk/166.md) · [Frozen student](../DISTILL.md) · [165 result](../../../results/165-reader/report.md)

**A separate, removable release decision.** The 165 student still chooses the bytes. A gate can keep them or return `UNKNOWN`. On removal, the original student is already there. No checkpoint conversion, live routing change or new teacher. The ordinary `v1 world` commands and CSWORLD7 format are unchanged.

**Expectation before scoring.** The strict rule will probably make few or no changes. A single useful answer at the highest score during calibration can prevent every refusal. With exchangeable, tie-free article maxima and roughly equal numbers of calibration and audit articles, the chance that the largest maximum is in the audit is roughly one half. Ties can reduce that chance. The articles here need not be exchangeable. This is an illustration, not a measured risk. Read the strict result first and the budgeted result separately. Only the latter tests a trade with a small, explicit loss allowance.

## What the learner can see

[Trace](trace.h) checks the frozen answer, proof, score and nearest span against the ordinary student on every question. The optional observer in [distilled.h](../distilled.h) records the already computed span scores. A duplicate mention can be runner-up but cannot count as a different spelling. Punctuation stays attached to each retained slice. Keeping a whole passage as its support block is a valid reread. A missing deletion target or an empty parsed edit yields four zeroes.

| Fields, starting at zero | Observation |
|---|---|
| 0–15 | Original gate inputs |
| 16–17 | Gate support and strongest different spelling |
| 18–23 | Rarity-weighted question coverage and missing words |
| 24–31 | Keep the proposed evidence, then remove it |
| 32–39 | Remove the rarest other match from the question, then the rarest unmatched word |

[Policy](policy.py) keeps the internal action separate from the 165 scorer's spelling. Literal `UNKNOWN` can be an emission. A word like “the” can normalize to nothing. An old refusal stays a refusal. The private trace keeps the span even on a refusal. The gate uses only the 40 bytes or the old support. It cannot inspect names, row IDs, teachers, articles or human answers.

## What the owner's rule contributes

[Discovery](gates.py) asks which differences in observed context change the value of withholding a given answer. In each cell, G counts recoverable credit on unsupported questions, H measures all credit put at risk on answerable questions, and X charges again for exact answers. A test earns the increase in the sum of positive parts of 2G − p(H + X) at the five fixed prices. Joint tests can uncover an interaction that neither observation reveals alone. Each emitted question contributes once.

At a node the packed row masks give exact byte histograms and bit-plane sums. There are at most 120 single cuts and 7,020 pairs. Equal unordered row partitions need one score. That equality only applies to this table. It does not certify that two new passages can be swapped. The existing shared-context walk is frozen across arms. Compare with matched impurity to test the split criterion, with single cuts to test interaction, and with the edited views removed to test the extra observations. The cutoff and [integer forest](forest.cpp) are independent rivals.

## How to audit the job

1. [Driver](run.py) builds and tests inside its time limit. [Legacy checks](legacy.py) validate the saved source and artifact digests. [Inventory](pool.py) reconstructs the 165 selection in order and excludes every touched passage, cross-title copy and development overlap. Any old format exclusions are represented by ID only. The first data summary contains only counts.
2. A 256-question discovery prefix times all probes and the trace check. Its rows are reused once in discovery. The forecast prices the separate development verifier as another full trace, adds 25% to the remaining read cost and reserves five minutes for other work. An excessive forecast ends the job.
3. The isolated verifier compares the original rendered student column byte for byte. Fit on discovery and independent counting articles, save the rankings, then expose calibration outcomes. Cutoffs apply to whole score ties.
4. Save both blind tapes in one private prediction file per arm. The lock binds the build, source, counts, rankings, cutoffs, raw traces and prediction files. Only a separate scorer checks the lock and joins both sets of blind labels. It checks the old rendered metrics again and verifies every retained answer and explicit action. No tuning follows.
5. [Metrics](metrics.py) reports both contracts, matched comparisons, forecasts and collision bounds. Rates and differences use millionths. Divide by 10,000 for percentage points. Intervals include exact rational endpoints. Counts, summed credit and fitted scores have their own units. Brier reductions favor the new forecast when positive. The zero-loss and two-budget bounds apply to the frozen cells only. For an unresolved outcome the trace reports a fallback and no veto.

For **synthetic tests only**, with Python 3.12 and C++17, run from the repository root in a fresh output directory.

~~~sh
mkdir -p runs/evidence-fixtures/tmp
TMPDIR="$PWD/runs/evidence-fixtures/tmp" make -j2 -C binary/world OUT="$PWD/runs/evidence-fixtures/bin" evidence-check
~~~

The real job starts only from a pinned request. Inputs stay under the old read-only run. Keep the local log, per-row files, traces, trained tables, lock and binaries private. Only the aggregate metrics and a short reviewed report are candidates for publication.
