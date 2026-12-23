# 007 · Does testing a formula on fresh rows help?

Suppose a spreadsheet formula fits every example. Should the learner keep adjusting that formula, set it aside for testing, or decline to use it? This extends [experiment 006](BOUNDARIES.md) with a comparison that gives two policies the same sequence of questions and changes how they use the answers.

[Cases](trust_world.py) · [Policies](trust_policy.py) · [Evaluation](trust_experiment.py) · [Runner](trust_run.py) · [CPU replay](trust_verify.py)

## The experiment

The learner searches the same 25,711 distinct spreadsheet behaviors as 006. Following [contextual equivalence](../docs/context.md), multiple recipes for the same function have a single vote. The directed search asks which accessible row would separate the most pairs of leading candidates. Each workbook starts with 16 demonstrations, allows up to eight further questions and has 16 inaccessible rows. A submitted formula must match the clean answer on all 64 rows.

The practical question is whether a different use of evidence makes this fixed library safer to deploy. The learner cannot invent missing arithmetic operations here. It learns an action table from fully audited practice cases. Each extra row costs 1, declining costs 30 and submitting any incorrect formula costs 100. Unseen states with no support in the broader group default to declining.

| Policy | What changes |
|---|---|
| original | Relearn the 006 policy using its original seven training conditions and directed questions |
| exposed | Same procedure with two more families outside the library during training |
| refit | Same training as exposed. After four directed questions, ask up to four fresh random questions and keep fitting |
| checked | Same possible questions as refit. Freeze one finalist from each tier after four questions and track how often each fails on fresh rows |
| weighted | Same procedure as checked with fourfold training weight on clean original formulas |
| selected | Choose the lowest total cost among those five on separate development tasks, breaking ties in table order |
| unique | Answer at the first unique exact fit, or decline if there is no exact fit left or the budget runs out with ambiguity |
| decline | Always decline immediately |

Training works backward through the possible stopping times. The cost of asking again comes from the next policy's realized decision. The checked policies track zero, one or at least two fresh errors per finalist. States with fewer than eight actual examples pool first over fresh-error counts and then over the confidence gap. The weight changes training costs only. All policies may stop early. The evaluator generates entire traces for comparisons but charges only through the chosen stop. The number of questions after the fourth is included so we can see whether the learner ever uses the checks.

## New operations and controls

Training and development add modular addition and a scaled product, computed as `(y + x) % 4` and `(y * x) // 3` for an original result y and a raw input x. Evaluation keeps the eight 006 conditions and adds the median of y with two different inputs and the modular difference `(y - x) % 4`. The original average, median and modular difference are held out from training and selection. These three test conditions form the **novel** group. No behavior in these four added families belongs to another added family, the library, the averaging family, or the single-row exception family. Draws within a family can repeat.

Every condition has equal size, including both members of each indistinguishable twin pair. Each pair has identical demonstrations, queryable answers and priorities. The run fails if their traces or decisions differ. Deployment receives no group label or clean answer table. The random checks use distinct available rows with priorities independent of the measured answers. Different rows can still share a systematic error.

**Primary comparison** is the mean cost of checked versus original across all ten test groups. Its gain in `paired["all/checked-original"]["loss"]` is original cost minus checked cost. Positive favors checked. A gain within two paired block standard errors of zero is inconclusive. A negative gain beyond that range counts against the intervention.

To attribute any gain to freezing, compare checked with refit on matching question sequences. Compare exposed with original to isolate the effect of extra practice, which also increases the number of training examples. Compare weighted with checked on clean tasks and single-row exceptions. Compare with always declining before claiming practical value. Report answer rate, correct and wrong counts per task, accuracy among answers, questions and cost together. A policy that declines every task makes zero mistakes. Secondary comparisons are exploratory.

## CPU pilots

Two blocks at bases 898100 and 898200 each used 256 workbooks per condition. These [pilot counts](trust-results/pilot.json) cover 5,120 test tasks, including 512 clean original formulas, 512 exceptions and 1,536 novel operations.

| Policy | Answered | Correct | Wrong | Clean correct | Novel wrong | Exception wrong | Mean cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| original | 2,102 | 1,096 | 1,006 | 6 | 804 | 119 | 40.195 |
| exposed | 638 | 473 | 165 | 6 | 59 | 93 | 29.973 |
| refit | 699 | 525 | 174 | 6 | 67 | 94 | 29.956 |
| checked | 699 | 525 | 174 | 6 | 67 | 94 | 29.957 |
| weighted | 1,528 | 1,000 | 528 | 423 | 112 | 391 | 32.842 |
| selected | 699 | 526 | 173 | 6 | 65 | 94 | 29.937 |
| unique | 1,601 | 987 | 614 | 451 | 192 | 325 | 35.082 |
| decline | 0 | 0 | 0 | 0 | 0 | 0 | 30.000 |

The two pilots show little separation between freezing and refitting. Extra practice alone led to many more deferrals. Giving familiar formulas more weight recovered clean answers at the cost of accepting many exceptions. The larger run uses separate seeds. Two blocks provide little evidence about uncertainty.

## Reproduction and verification

Run these commands from the project root using the existing Python environment and a fresh output folder.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_trust*.py'
python binary/trust_run.py --profile pilot --stage smoke --out runs/007-local
python binary/trust_run.py --profile pilot --stage full --out runs/007-local
python binary/trust_verify.py --summary runs/007-local/summary.json --indices 0 1
~~~

That quick rehearsal uses two blocks with eight workbooks per condition. To regenerate the two larger pilots above use the same environment.

~~~sh
PYTHONPATH=binary python - <<'PY'
from trust_experiment import accumulate, blank, block, summarize
p = blank()
for base in (898100, 898200):
    accumulate(p, block(base, 256)[0])
s = summarize(p)
print(s['block_digests'], s['selections'], s['totals']['all'])
PY
~~~

The GPU design uses 128 independently trained blocks with bases 900000 + 100j for j from 0 to 127. Practice, development and test use offsets 0, 10 and 20. At 256 workbooks per condition this yields 294,912 practice tasks, 294,912 development tasks and 327,680 test tasks. Smoke compares 19,936 integer outputs with CPU and checks the [reference digest](trust-results/cpu.json). A separate timing block estimates runtime.

Once a complete summary is published, use the reviewed code commit and a local copy of the summary. Choose the replay indices **after** publication.

~~~sh
python binary/trust_verify.py --summary results/007-calibration/summary.json --sample 2
~~~

The verifier sums all 32 published score columns against the totals, checks the ordered digest list, and independently recomputes selected blocks on CPU. Use `--indices` to repeat a particular check. Each digest covers trace signatures, policy signatures, selection, test counts and scores. These checks can detect discrepancies. A sample cannot establish the correctness of every block, prove which hardware ran the computation, or rule out shared bugs.
