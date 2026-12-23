# 006 · Can the spreadsheet learner tell when it cannot answer?

A spreadsheet can have several plausible formulas, a faulty example, or a rule beyond the learner’s reach. These can look very similar at first. In this experiment the learner decides when to submit an old formula, combine it with another operation, buy another test or leave the problem open.

[CPU pilot counts](bound-results/pilot.json) · [Formula library](bound_bank.py) · [Cases](bound_world.py) · [Search](bound_search.py) · [Decision policy](bound_policy.py) · [Evaluation](bound_experiment.py) · [Runner](bound_run.py)

## When a perfect fit can be wrong

The [005 spreadsheet](SHEET.md) has three editable two-bit inputs and 64 possible rows. We reuse its six anonymous buttons. One calibration of the 96 button and input combinations lets us simulate 17,496 original programs. Only 1,992 give distinct answers on the complete grid. Following [contextual equivalence](../docs/context.md), each distinct behavior gets one vote, regardless of how many formulas express it.

For every retained result F, try a fourth instruction that combines F with A, B or C in either order using any learned button. This produces **23,719 additional behaviors** after removing duplicates. The search retains an executable recipe for each of the 25,711 behaviors. The grammar and the option to extend it are supplied. The learner picks a recipe and decides whether to trust it. Extending the grammar further would require a new experiment.

Each task begins with 16 example rows. Of the other 48, the learner can ask about up to eight distinct rows from 32 available choices. Sixteen rows remain inaccessible. We score a submitted recipe against the clean answer on all 64 rows. Even one error counts as a wrong submission.

## Eight conditions

Every block has the same number of examples per test condition. The policy receives no condition labels.

| Condition | How the answer is generated |
|---|---|
| Known | A uniformly sampled original behavior |
| Composed | A behavior that requires the extra instruction in this library |
| Bad demo | An original behavior with one incorrect worked example |
| Noisy | An extended behavior with a 10% independent chance of a wrong observation per row |
| Exception | One true output of an original behavior is changed. The result must lie outside both tiers |
| Unseen | Average an old result with one raw input, rounding down. Keep only results outside both tiers. This operation is absent from training and budget selection |
| Twin A and twin B | Two different in-library behaviors with identical responses on all 48 accessible rows, including every possible question |

Twin pairs come from adjacent behaviors in sorted library order that differ on 1–16 rows. We randomize sides and sample 48 accessible rows where the two agree. Both get the same demos and question priorities. The runner checks their histories, questions and decisions for exact equality. They provide a direct test of abstention. Even a perfectly designed question cannot distinguish the two here.

## What the model learns

At each step we count disagreements with observed rows for every candidate. The directed strategy selects the available row that separates the most pairs of equally good leaders across both tiers. If their predicted answer counts on that row are $n_0,\ldots,n_3$, its score is

$$
\left(\sum_i n_i\right)^2-\sum_i n_i^2.
$$

This is twice the number of disagreeing pairs. Random priorities break ties. The random control follows the same priorities without the disagreement score. A single leader therefore gets a random cross-check if the policy decides to ask again.

The policy groups observations by the leading tier, number of contradictions (0, 1, or 2+), whether the leaders tie and can still be distinguished, and the margin over the runner-up. Sparse margin groups with fewer than eight examples pool within their parent. Entirely unobserved parents defer. Otherwise the action with the lowest empirical cost wins. A wrong formula costs 100, deferring costs 30 and each extra question costs 1. These are experimental preferences.

**Training feedback matters.** After practice tasks, a simulated grader supplies a pass or fail bit for each leading recipe at each step by checking the full answer. Backward induction learns whether another question was worth its cost, using the subsequent learned decisions. No pass or fail feedback, hidden answers or class labels are available during test decisions. We compute all eight possible steps offline to compare policies. Each decision only sees its own prefix and pays for the questions through its stop.

CUDA uses binary one-hot matrix products for match and vote counts. Integer totals fit exactly in float32, and pair scores use int64. The GPU smoke run must match a separate NumPy implementation for all decisions, margins, tie counts, possible splits and selected rows.

## CPU evidence before the 4090 run

A small rehearsal used two blocks of eight tasks per condition. The policy declined all 32 twin cases and submitted 18 incorrect formulas on the 32 cases outside its library. We then used two independent blocks at the planned GPU batch size, 256 cases per condition. These are pilot observations. All later GPU seeds are separate.

| Larger CPU pilot | Exact | Wrong | Deferred | Total |
|---|---:|---:|---:|---:|
| Known | 1 | 0 | 511 | 512 |
| Composed | 338 | 0 | 174 | 512 |
| Bad demo | 387 | 9 | 116 | 512 |
| Noisy | 278 | 29 | 205 | 512 |
| Exception | 0 | 101 | 411 | 512 |
| Unseen | 0 | 217 | 295 | 512 |
| Twins combined | 0 | 4 | 1,020 | 1,024 |
| **All** | **1,004** | **360** | **2,732** | **4,096** |

The model usually declined the indistinguishable cases. It also declined 511 of 512 clean original tasks. A rare exception can be completely absent from observable evidence. Declining can therefore lower the error count while losing many solvable tasks.

| Comparison | Coverage | Correct among answers | Mean questions | Mean cost |
|---|---:|---:|---:|---:|
| Learned stopping and directed questions | 33.30% | 73.61% | 2.00 | 30.80 |
| Learned stopping and random questions | 12.72% | 73.13% | 1.09 | 30.69 |
| Fixed question count selected on development examples | 28.39% | 64.75% | 1.50 | 32.99 |
| First unique exact fit | 35.08% | 67.29% | 2.90 | 33.85 |
| Force a choice after eight questions | 100% | 54.42% | 8 | 53.58 |
| Always defer | 0% | — | 0 | 30.00 |

The larger pilot did **not** beat always deferring on cost. The full run tests whether that result holds. Two pilot blocks are too few to draw a firm conclusion.

## How to read the GPU result

The primary comparison is paired mean cost against a fixed question budget with the same directed strategy and a learned terminal decision. Also compare random exploration, first unique exact fit, always defer, and forced submissions after eight directed probes with or without the extra formula tier. Both forced arms use the same questions. The random strategy trains its own stopping rule. The unique-fit control declines immediately when no exact formula remains, and at the question limit if several remain.

Positive paired gains indicate lower cost, fewer false answers, fewer questions or more answers or correct solutions, depending on the field. Standard errors use whole training and test blocks as independent units. Treat differences within two standard errors of zero as inconclusive. Report answered accuracy and coverage together. In particular, check the false submissions on exceptions and unseen operations alongside the cost of declining clean known tasks. Deferral alone cannot prove the system recognized why it could not answer.

We sample behaviors with replacement. A recipe can recur in later blocks. The decision rule sees summaries of how well candidates fit, never their identities. The distribution gives equal weight to the eight conditions, including both sides of each twin pair. Conclusions depend on those weights, the available probes, the formula library and the costs.

## Reproduce on CPU

From the project root with Python 3.12 and NumPy 2.3.5, use a fresh output folder.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p runs/006-tmp
export TMPDIR="$PWD/runs/006-tmp"
python -m unittest discover -s binary -p 'test_bound*.py' -v
python binary/bound_run.py --profile pilot --stage smoke --out runs/006-pilot
python binary/bound_run.py --profile pilot --stage full --out runs/006-pilot
~~~

The small rehearsal bases are 799500 and 799600. To reproduce the larger CPU pilot, run the following and compare its digest with the pilot file.

~~~sh
PYTHONPATH=binary python - <<'PY'
from bound_experiment import accumulate, blank, block, summarize
p = blank()
for base in (798100, 798200):
    accumulate(p, block(base, 256)[0])
s = summarize(p)
print(s['digest'], s['rates']['all'])
PY
~~~

Each block uses its base for training, base + 10 for fixed-budget selection and base + 20 for scoring. Training and development each have seven conditions. Testing has all eight. The [CPU smoke reference](bound-results/cpu.json) covers 148 search trajectories with 89 integer outputs each. The [compute protocol](../COMPUTE.md) governs the full GPU run.
