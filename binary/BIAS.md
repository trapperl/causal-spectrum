# Can a stored rule bias a binary prediction?

The model learned a correction for **85 of the 87 wrong rules** accepted in the [earlier rare-exception test](REUSE.md#when-old-memories-mislead). Each repaired rule agreed with its simulator on **every finite action sequence**, including sequences outside the test set. All 96 exact rules in the control group stayed exact.

The model learned from noisy observations in simulated worlds. We supplied the learner with three possible responses to a stored bit and a restricted search for contexts. It learned when to keep the bit, reverse it or use new evidence. It never received a label saying that its memory was biased. It can still learn the wrong correction if its observations share a fault.

[CPU counts](bias-results/bias.json) · [Short checks](bias-results/short.json) · [Scale experiment](#how-many-checks-need-to-be-fresh) · [Reproduction](#reproduce)

## Revisiting the previous mistakes

We [reconstructed](bias_source.py) the earlier [100 proposals](bias-results/memories.json) and their [100 rare-exception twins](bias-results/near.json), matching the original choices and validation counts. We included all proposals that had passed the original threshold of at most one miss in 24 checks. This gave 98 controls and 87 rare-exception rules. These are the first transfer trials in REUSE.md, separate from the later set of 300 routing tasks.

The [simulator](bias_rare.py) supplies three readings per new history. Each reading independently flips the correct answer with probability 20%. We supplied a search over the last one to eight actions. The learner can add at most one exception. It sees neither the four-action length used to create the exceptions nor the correct ending. This constraint makes the problem easier than unrestricted rule discovery. The model has access to exactly the kind of feature that matters.

| New noisy histories per rule | Exact out of 87 | Right on rare events | Overall accuracy | Exact controls out of 98 |
|---|---:|---:|---:|---:|
| Old rule alone | 0 | 7 / 2,155 | 98.71% | 96 |
| 512 | 36 | 987 / 2,155 | 99.25% | 96 |
| 4,096 | **85** | **2,146 / 2,155** | **99.92%** | **96** |

The smaller budget uses a prefix of the larger one. Histories used for learning have 12–30 actions. Both evaluations use the same 2,048 new histories of 40–64 actions per accepted rule. The rare-event denominator counts histories where the original world and its exceptional twin differ. An ending of four independent ternary actions occurs about once in 81 histories, giving roughly six examples at the smaller budget and 51 at the larger one.

### Which mistakes did memory cause?

We scored the exact same test readings twice. A direct vote uses three readings. The comparison that favors memory gives the stored bit two more votes, so memory decides split readings and unanimous evidence wins. This fixed weight is an experimental choice. A prediction counts as **harmed by memory** only if adding the two votes changes a correct direct prediction to an error. The opposite change counts as help.

Across 178,176 rare-world decisions, memory harmed 887 and helped 16,908. The learned correction with 4,096 histories fixed **847 of those 887** and preserved **16,905 of the 16,908** benefits. Across *all* decisions, it fixed 2,497 errors and spoiled 75 previously correct answers relative to the weighted vote. These broader totals include cases where the direct vote and the weighted vote agreed. A global policy of trusting fresh readings alone scored 89.57%, compared with 98.56% for the weighted vote.

The gate can decide before the new readings arrive whether a context warrants distrust. It estimates the reliability of a class of cases. It cannot always tell whether a particular fresh reading or memory is right. The truth used to count harm and benefit is visible only to the evaluator.

### Two failures that accuracy hides

- In world 62, case 19, the learner found the correct exception `CBAB`. The underlying rule already failed on `AB`. The patch passed all 2,048 long tests and still failed the [exact check](discovery_equiv.py).
- In world 63, case 13, the initial rule had broader errors. The learner used new readings for sequences ending in `CAA`. That left errors elsewhere, including `AA`. All 75 newly spoiled predictions came from this case.

Exactness is checked by traversing the reachable pairs of machine states after applying the patch. A rule that calls for noisy readings cannot guarantee agreement on all possible observations. Both pre-existing errors in the control group also survived, despite 200,704 correct long predictions out of 200,704.

After seeing these failures, we added an [exploratory check](bias_audit.py). For every sequence of zero to four actions, we drew two independent panels of 21 noisy readings. A deterministic answer is flagged if both majorities contradict it. This costs 5,082 additional readings per world. The check never changes the model. At the larger budget, even the subset through length three caught all four remaining flawed rules across the two groups, without flagging any of the 181 exact rules. At 512 histories the full check flagged 48 of the 51 remaining rare-world failures. We selected this check after inspection, so those figures need replication on new tasks.

## When to keep, reverse or ignore a memory

A separate [controlled experiment](bias_world.py) starts with all 100 old pair proposals, including rejected ones. These worlds deliberately define the new answer in relation to the stored prediction. This isolates memory dependence. It does not test whether the old proposal was correct in its original world.

Each row has eight anonymous binary features. Two randomly chosen features determine a hidden context in the local, random and mixed cases. The identities of these features and their meanings vary across worlds. Within each world the learner sees 512 short histories with noisy observations and predicts 256 longer ones. The same words, stored bits and noise draws serve all eight conditions, giving 25,600 predictions per row below. Seeds 111–115 each cover 20 old rules.

| Condition | Readings alone | Memory gets two votes | One global choice | Learned by context | Rolling update |
|---|---:|---:|---:|---:|---:|
| Old rule stays valid | 89.54% | 99.30% | 100% | 100% | 100% |
| Old rule reverses everywhere | 89.54% | 51.10% | 100% | 100% | 100% |
| One context reverses | 89.54% | 87.51% | 88.64% | 100% | 99.32% |
| One context becomes random | 89.54% | 93.28% | 87.80% | 97.41% | 91.44% |
| Two keep, one reverses, one random | 89.54% | 81.36% | 89.54% | **97.29%** | 94.45% |
| Exceptional context absent during learning | 89.54% | 87.51% | 75.37% | 75.37% | 92.35% |
| Earlier exception disappears | 89.54% | 99.30% | 90.10% | 75.37% | 95.82% |
| All readers share a local fault | 70.08% | 86.80% | 71.81% | 75.37% | 75.36% |

In the mixed worlds the model found the right action class for all 25,600 decisions. It kept 12,817 old predictions, reversed 6,306 and used the readings on 6,477. The 694 errors came from majority votes in the unpredictable group. Scrambling the alignment between contexts and learning examples reduced accuracy to 89.54%. Forbidding reversal gave 94.70%. The context policy removed all 3,659 memory-induced errors but also lost 331 of 1,567 benefits. In the random group, past performance cannot reveal which individual guesses would have been lucky.

The rolling version starts from the same model, then learns again every 32 predictions using only the previous 128 observations. We chose the schedule. After an old exception disappeared, accuracy rose from 75.41% in the first block to 100% in the last four. The smaller window also threw away useful history, especially when one context became random.

**A shared error can look exactly like a real change.** In the last row all model inputs are identical to the local reversal row. The underlying world still follows memory, but all readers receive a common reversed signal in that context before their individual noise. Both versions made the same decisions in the two worlds. They could not distinguish them without some additional independent observation.

## How the learner uses the math

The [policy](bias_policy.py) uses the project's [context partitions](../docs/context.md) and [packed binary masks](logic_rules.py). A context is useful if separating it changes which prediction best anticipates other observations. No eigensolver, neural training or clean error labels enter this search.

Let $m$ be the number of the three reports that disagree with memory on one history. The cost of keeping memory is $m$. Reversing costs $3-m$. To estimate how well readings predict one another, each reading predicts its cyclic neighbor. The cost is zero for unanimity and two otherwise. This proxy prevents using a vote to grade itself. At prediction time the reading action uses the majority of all three. With independent 20% errors and a correct memory, the expected costs are 0.60 for keeping, 2.40 for reversing and 0.96 for reading. With an unrelated memory, both memory costs become 1.50. These expectations explain the behavior. The learner receives no noise rate.

For context tables, we enumerate the 93 subsets of up to three of the eight bits, counting disagreements by bit intersections and population counts. We minimize total disagreement plus eight per additional cell. Ties favor fewer keys, then earlier column combinations. Within a cell, ties favor reading, then keeping, then reversing. For action endings, the same losses are compared with keeping the old rule everywhere. A single exception must improve the total by more than 12. The search prunes an ending if even three points per matching example could not beat the current best. It prefers shorter endings on ties. The search bounds and penalties are design choices. They impose no guarantee for other distributions.

## How many checks need to be fresh?

The earlier [RTX 4090 noise control](REUSE.md#optional-gpu-scale-test) compared two endpoints. In this new **CPU batch**, we tried 30 settings across two banks, three observation conditions and five amounts of independent validation. The [full results](bias-results/batch.json) cover 1,966,080 selections in 353.44 seconds. We reused each selection across the five validation settings. The comparisons are paired, with only five distinct sets of probe words.

For each seed, we use 24 sequences to select a rule. The 24 checks permit one mistake. With six fresh checks, for example, the first six come from new sequences and the remaining 18 are exact copies of the original observations, including any errors. A third set of 24 separate sequences measures clean prediction accuracy. Neither the checks nor that audit can change the selected rule.

The random condition uses independent fair labels. The clean condition draws a target uniformly from the two-rule combinations in the recurring bank, including any duplicate behaviors. The noisy condition flips 10% of its observations independently in expectation. Both banks contain the true rule in these last two conditions. We score an audit failure for any mistake on the 24 clean audit sequences. Passing this finite audit is weaker than the state equivalence test above.

**How often did a selected rule pass validation and fail the audit?** Each cell counts false passes out of 327,680 episodes. With random labels every pass is false. The columns give the number of fresh checks out of 24.

| Observations | Rules | 0 | 6 | 12 | 18 | 24 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 49 | 2,367 | 679 | 95 | 9 | 0 |
| Random | 139 | 13,579 | 2,130 | 195 | 7 | 0 |
| Clean | 49 | 93,847 | 78,125 | 56,187 | 43,769 | 37,720 |
| Clean | 139 | 101,574 | 82,328 | 57,406 | 43,770 | 37,158 |
| Noisy | 49 | 73,964 | 32,389 | 16,177 | 9,452 | 5,712 |
| Noisy | 139 | 121,996 | 43,643 | 17,434 | 8,554 | 4,586 |

**What did we give up?** For 139 stored rules with noisy observations, the share of accepted rules that failed the audit fell from 68.94% to 16.17%. It fell on every seed. Yet fully fresh validation kept just 23,780 of the 90,882 selected rules that would have passed the audit. The one-error limit is stringent when 24 readings contain 2.4 errors on average.

| Fresh checks | Accepted | Accepted and passed audit | Failed audit among accepted |
|---|---:|---:|---:|
| 0 | 176,957 | 54,961 | 68.94% |
| 6 | 89,539 | 45,896 | 48.74% |
| 12 | 55,152 | 37,718 | 31.61% |
| 18 | 39,049 | 30,495 | 21.91% |
| 24 | 28,366 | 23,780 | 16.17% |

The smaller bank selected 120,236 rules that passed the clean audit under noise, versus 90,882 with the larger bank. This benchmark deliberately favors the smaller bank by drawing every structured target from it. The comparison suggests testing a noise-aware tolerance and deciding when to expand the search. It does not establish a general advantage for smaller memory banks.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 at the repository root. The context and rare-event studies run on CPU. Two independent runs produced byte-identical reports and compressed traces. The [verifier](bias_verify.py) checks both sets of traces with dense tables, exhaustive suffix counts and a separate state traversal. The short audit runs afterward.

~~~sh
python binary/bias_source.py --family pair --out runs/bias/memories.json
python binary/bias_source.py --family near --out runs/bias/near.json
cmp runs/bias/memories.json binary/bias-results/memories.json
cmp runs/bias/near.json binary/bias-results/near.json
python binary/bias_bench.py --out runs/bias
python binary/bias_verify.py --out runs/bias
python binary/bias_audit.py --out runs/bias
cmp runs/bias/bias.json binary/bias-results/bias.json
cmp runs/bias/short.json binary/bias-results/short.json
python -m unittest discover -s binary -v
~~~

The [scale script](bias_scale.py) reads the [saved bank](reuse-results/bank.json). It writes a new summary in each directory. The [comparison](bias_compare.py) checks settings, counts and the digest of the selected rule IDs. The [smoke](bias-results/smoke.json) and [batch](bias-results/batch.json) CPU references were run from a working copy without Git metadata, so their commit fields are null. Both contain the bank digest. Timing and local environment metadata can differ.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/bias_scale.py --device cpu --suite smoke --out runs/bias-smoke
python binary/bias_compare.py --reference binary/bias-results/smoke.json --result runs/bias-smoke/summary.json
python binary/bias_scale.py --device cpu --suite batch --out runs/bias-batch
python binary/bias_compare.py --reference binary/bias-results/batch.json --result runs/bias-batch/summary.json
~~~

The GPU path needs the [local CUDA environment](../COMPUTE.md). Use separate output folders. CUDA smoke mode compares all 1,536 selected IDs with NumPy. In full mode the script checks 16 integer winners per seed, condition and bank, and saves a digest covering all selected IDs. Seeds 126–135 are reserved for confirmation after the GPU has reproduced the CPU batch.
