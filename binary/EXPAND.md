# 085–086 · Larger byte tables and changing physics

[Earlier design](FRONTIER.md) · [Runner](expand_run.py) · [Smoke fingerprints](expand-results/cpu.json) · [Compute protocol](../COMPUTE.md)

085 asks what we gain by storing more context and seeing more text. 086 asks how quickly a model can recover when the world changes without warning. Both use the integer count-and-vote learner. They fit separate tables. No new dependencies, downloads, neural training or dense matrix products are needed.

## 085 · Does the larger model help?

[Data split](expand_corpus.py) · [Additional files](expand_sources.json) · [Tables](expand_tables.py) · [Evaluation](expand_language.py) · [Generation](expand_sample.py)

In [083](../results/083-reader-confidence/report.md) the original reader benefited from four times as many examples sampled from the same corpus. Here the reader stays fixed while the underlying next-byte tables grow. Evaluate all six combinations of training corpus and table depth. Score each with and without retrieval.

| Cumulative training set | Files | Eligible next bytes | What changes |
|---|---:|---:|---|
| original | 294 | 3,567,005 | Original 077 and 083 Markdown training split |
| prose | 419 | 4,273,992 | Add 125 project Markdown documents including earlier reports, requests and documentation |
| mixed | 1,577 | 11,117,213 | Also add 1,158 project Python files, read solely as bytes |

The language comparison uses prose versus original. The mixed arm is a separate test of adding code. It changes the domain as well as size. These are project documents, with related topics and repeated templates. They cannot establish general language ability.

The [original](shared_text.json) and [additional](scale_corpus.json) 077 manifests keep their existing holdouts. The expansion manifest fixes names and a SHA-256 digest of the ordered triples of path, byte length and Git blob ID per group at the 084 results commit. Reject links and duplicate files. No context crosses a file boundary. The first 256 bytes in each file supply history only. Development profiles substitute disjoint subsets of the original training pool for all splits.

### Model and controls

The original model looks up the most recent one, two, …, six bytes. The larger model extends that sequence through twelve. At each depth, count next bytes and compute integer votes using the existing prior, shrinkage and width weights. The multiplier is 2 to the power of depth minus one, capped at 1,024. This is a direct test of extending the existing rule. Large weights on rare long matches may hurt prediction.

Each corpus is fitted once per device. The six-byte model is an exact prefix of the twelve-byte model. Its clean 077 digest must reproduce. For deeper keys, the address of the parent's first stored entry identifies the entire preceding context. Append the older byte to this address. A missing parent prevents all deeper matches. This keeps keys exact without packing twelve raw bytes into one machine word. CPU and CUDA must agree on both table layouts and all 256 votes at both depths. The 512 recorded columns are two distributions over 256 byte values. Report the smaller and larger layouts including their position maps. Fit and joint prediction times cover both depths together.

Rebuild the two original 083 readers on the original training split only. Retain 083's rule in which the larger reader selects the address and the smaller reader sets the boost. Use the identical 256-byte history, address and relative weight across every model size for each scored target. Require matching reader digests and exact original six-byte prediction hashes and loss with and without retrieval on the 083 transfer documents. No keeper or Wilson adjustment is used.

### Locked evaluation

Fit all models before opening evaluation files. Predictions use true preceding bytes, with the current target available only to the scorer. Lower bits per byte is better.

- **New reports** cover experiments 061–084, one independent comparison per report across 206,579 targets. Training requests and reports end at 060. The older research documents may discuss related work.
- **Transfer** reuses the 22 JEPA documents from 083 across 149,109 targets. Average within the same 11 report/protocol pairs as 083. This is a regression check on familiar evaluation documents.
- **Unseen spans** are the targets whose preceding 31 bytes plus the target itself do not occur together anywhere in the largest training set. Use the same evaluation mask for every model. Only the scorer sees it. A unit with no eligible targets is excluded from that subset. This diagnostic reduces the influence of verbatim passages.
- Report pooled loss, correct counts and accuracy for all methods, plus paired gains on all and unseen positions. Each saved file row gives correct count, sum of bit losses, unseen correct count and unseen sum of bit losses in that order.

For the primary comparisons use models with the fixed reader. Require each of the following.

1. Adding prose at depth six improves loss on new reports by more than two paired standard errors.
2. Increasing depth from six to twelve at the same expanded prose size improves loss there by more than two paired standard errors.
3. The expanded twelve-byte model improves over the original six-byte model on the new reports, both overall and on unseen spans, by more than two paired standard errors in each case.
4. On the transfer set the lower bound of the same overall gain exceeds −0.02 bits per byte.

Report each verdict. A separate code verdict requires a supported gain of mixed over prose at depth twelve on new reports. Keep all raw-table controls and adverse outcomes. The small development pilot favored six over twelve on all eight stand-in report files. This is a reason to keep the comparison.

### Sustained generation

Generate 1,024 more bytes from each of three fixed 256-byte prompts at each depth for each corpus, for 18,432 generated bytes total. At each step the next input is the reader-boosted model's own draw. Pair the 64-bit random quantiles across conditions. No correction, reset or reference text enters the continuation. Record batch-one CPU time, hashes, printable bytes, UTF-8 validity, distinct bytes, longest constant run, repeated overlapping 32-byte windows, and nonoverlapping output blocks of 32 bytes found anywhere in one corresponding training file. Time excludes the copy audit. Retain no raw text in the public results. This measures copying, repetition and throughput. It does not score semantic coherence.

## 086 · Can the model notice a law change?

[Experiment](expand_switch.py) · [Tests](test_expand_switch.py) · [084 results](../results/084-continuous-flow/report.md)

**Why one command stream per board?** In 084 every plan had its complement. For every board and goal, reversing the material produced the same true counts as complementing the commands. Both active materials chose an optimal plan in 47 of 48 board–goal cases and missed the same case. The independent unit for the 084 paired estimates was already the board. For 086 there is no plan menu. Each independent board receives one random sequence of commands, shared only with a matched control world. Report all six directions of change separately as descriptive counts.

### What is observed

Rebuild 081's labeled 64 × 64 model with the same training seed, positions and digest. As in 084, compile the model's 177,147 ternary input combinations and apply the supplied row-width conversion to 128 × 128. Rain and drainage are known external events, with the same forcing in both worlds. Exclude the rim and the two edited rows from inference and scoring.

Each of 24 starting boards receives one calibration transition under a randomly chosen material. Split into two identical copies after observing it. Score 128 more transitions per copy. One copy stays under that initial law. The other changes three times without warning. Choose the switch triple uniformly subject to each of the four intervals lasting at least 16 steps. At each change choose either of the other laws with equal probability. The hidden schedule is available only to the scorer. The candidate laws are normal sliding, reversed sliding and vertical-only. Their update tables stay fixed.

Before each observation, build the three candidate predictions. Lock the adaptive choice, the first remembered material held fixed, and a blind cellwise majority. After observing the true next frame, retain the byte identifying the least-mismatching prediction, breaking ties by lowest code. Report a separate known-law reference. This procedure updates memory without changing learned weights. It tests re-identification among familiar laws.

### Two forecast horizons

- **Online.** The latest real frame is observed after a prediction is committed. Report the surprise step, the next step, steps two and three after the switch, later steps, the pre-switch period and the static control separately. Report the fraction right before each switch and after one and two observations, detection lag, unrecovered changes and false switches on stable segments. Score law-sensitive cells wherever the true one-step outcomes from the same observed frame would differ across laws. The mask cannot enter prediction.
- **Eight steps without corrections.** From the current observed frame, freeze eight forecasts under each possible issue-time material using the known command and rain sequences. Commit the chosen path before observing the first step. Score the transition from step seven to step eight with no intermediate updates in that forecast. Report all blocks, the three switch-containing blocks per board and the thirteen unchanged blocks separately. The known-law diagnostic knows only the material at issue, never subsequent changes.

Motion IoU divides the number of changed cells with both endpoints exactly right by the union of true and predicted changes. Compute ratios within each board before averaging. Gains are paired across 24 starting boards, never across individual cells, events, directions or twins.

| Required check | Threshold |
|---|---|
| Detect switches | Correct material after one changed transition in at least 90% of the 72 events |
| Stability | At most 1% false switches on static twins |
| Activity | At least 5% changing interior cells in the last quarter |
| Recovery | At least 90% correct on law-sensitive cells after switches, excluding the surprise steps |
| Online motion | At least 0.90 IoU over all changing-world online steps, including surprises |
| Eight-step motion | At least 0.80 IoU on final transitions across all locked blocks |

The last three checks also require supported gains over both frozen memory and blind majority. Require all six for a pass. A quick recovery after one observation does not mean the unannounced change was predicted in advance.

## Reproducibility

Use the individual pinned requests and the existing 4090 environment. The scored seeds are reserved for one full run after unit tests and smoke pass. Smoke checks integral outputs against CPU fingerprints. The runner records per-device timings, versions and memory. Review reconstructs the numerical comparisons and decisions from saved counts and verifies record linkage. It does not regenerate samples or simulate the worlds again.

Use unrounded paired differences. Report the mean gain with one standard error, the sample standard deviation divided by the square root of the number of units. Positive favors the first method named. Gains above two standard errors are supported, below minus two are adverse, and otherwise inconclusive. A lower bound subtracts two standard errors. Use exact integer agreement and absolute tolerance 1e-12 for derived statistics. No multiplicity adjustment. Treat these as exploratory comparisons.
