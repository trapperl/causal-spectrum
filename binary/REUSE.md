# When should a binary model reuse a discovery?

The model learned to keep its proposed combination of old rules when it missed at most **three of 24 checks**. With more misses it started over. We froze that choice before testing 300 new tasks.

| Strategy | Exact rules out of 300 | Wrong rules accepted | Unresolved | Forced prediction accuracy |
|---|---:|---:|---:|---:|
| Always start over | 95 | 6 | 199 | 76.61% |
| Always reuse | 157 | 23 | 120 | 87.86% |
| Learn when to reuse | **221** | **24** | **55** | **95.99%** |

The learned strategy needed 1,827,147 noisy readings compared with 2,707,194 for starting over, a 32.5% reduction in this evaluation. It spent more than always reusing memory, which used 1,715,721. These counts cover the fresh tasks. They exclude the cost of acquiring the original memories and learning the cutoff.

**A high prediction score can hide a false explanation.** The learned policy accepted 245 rules. Of these, 221 were exact and 24 were wrong on at least one possible action sequence. Rare exceptions caused 22 of those 24 errors. This benchmark measures mistaken commitments to executable rules. It gives no estimate of hallucinations in natural language.

[Memory bank](reuse-results/bank.json) · [Transfer](reuse-results/reuse.json) · [Repair](reuse-results/revision.json) · [Fresh tasks](reuse-results/routing.json) · [Reproduce](#reproduce)

## A new rule built from old ones

The [earlier experiment](DISCOVERY.md) learned to predict when a sensor answer needed to be reversed. Here we work directly on those correction bits in a resettable simulator with the same three action symbols. The model receives noisy answers to sequences of actions. We separated out the older sensor prediction to isolate transfer. We did not test learning a new sensor encoding.

The [bank builder](reuse_bank.py) reads only accepted new rules from earlier saved models. It never uses a simulator label, hidden mechanism, or exactness verdict. It groups memory states by [equivalent future behavior](../docs/context.md). It first splits states by current output, then refines groups whenever an action leads to different groups. At convergence it drops redundant states and names the rest in traversal order. This lets the learner recognize identical rules even if their state labels differ.

- The 569 accepted discoveries reduced to 139 distinct behaviors.
- We chose to reuse only the 49 that appeared in at least two earlier worlds. Those tables remained frozen throughout.
- The [learner](reuse_policy.py) compares 11,860 candidates. It can use a constant, one remembered rule or its inverse, or a pair joined by any Boolean function that depends on both inputs.
- At each step it chooses a sequence from a fixed pool of 512 whose predicted answers most evenly split the current lowest-error candidates. It uses a seeded random fallback when no such split is possible.

We supplied this way of combining rules and selecting probes. The model chooses which memories, how their bits interact and what to ask. A new composite is a synchronized pair of existing state machines plus a four-bit truth table. No stored transition is fitted again.

In world 61, case 12, it chose two previous rules and learned that the output should be one when their answers differ. This works on every action sequence in the original task. Its paired task reverses the answer on histories ending in BBCA. Both versions passed all 128 randomly sampled long predictions with the same proposed rule. The BBCA experiment exposed the mistake.

## Initial comparison on 100 distinct combinations

The [simulator](reuse_world.py) drew pairs of different types of switch, counter, armed switch and delay line, with fresh action assignments. It combined their answers using one of five two-input operations. We excluded constant behaviors, repeated tasks, and behaviors equivalent to any of the 139 saved rules or their inverses. This deliberately tests a favorable setting in which old parts can solve a new task. Every trial starts independently from the frozen bank.

| Method | Search plus validation probes | Exact proposals | Exact and accepted | Correct on 12,800 longer sequences |
|---|---:|---:|---:|---:|
| Learn from scratch | 24 + 24 | 0 | 0 | 8,983 |
| Recall one rule, its inverse or a constant | 24 + 24 | 0 | 0 | 10,027 |
| Combine using random probes | 24 + 24 | 58 | 57 | 12,040 |
| **Combine using chosen probes** | **24 + 24** | **98** | **96** | **12,800** |
| Learn from scratch with a larger budget | 512 + 24 | 21 | 21 | 11,750 |

The [from-scratch learner](reuse_cold.py) refines prediction failures into memory states, with room for 64 states. Each probe includes seven readings with independent 10% errors. The learner uses the majority. The independent 24 checks accept a proposal after at most one miss. All methods share the same noise for identical queries. Longer tests have 32 to 60 actions and score clean response bits, including predictions from rejected proposals. The exact check explores all reachable pairs of proposed and simulated states. It can expose errors that a random sample misses.

Of 100 actively composed proposals, 96 were exact and accepted, two were exact and rejected, and two were accepted despite being wrong. The earlier prediction scores alone could have suggested perfect learning.

### When old memories mislead

| Condition | Accepted out of 100 | Incorrect among accepted | Still accepted after targeted check |
|---|---:|---:|---:|
| New combinations | 98 | 2 | 98 |
| Same combinations with one exceptional ending | 87 | 87 | 0 |
| Familiar single mechanisms | 97 | 0 | 97 |
| Unrelated random machines | 4 | 4 | 0 |
| Unstructured answers | 0 | No commitments | 0 |

The paired exception reverses the output for one of the 81 possible four-action endings. A separate targeted audit tries every ending after a fresh ten-action prefix until it finds a reproducible disagreement. Each apparent conflict gets two repeat probes. The audit caught all 87 mistaken acceptances in that condition. It was designed with the exception length in mind. It missed the two initial errors on the regular combinations. A trial in world 61, case 7, already fails on the short sequence AA. Neither the later learners nor the cutoff search received audit findings.

## Learning only the remaining error

In the [second experiment](reuse_revise.py) we ignored the targeted audit. We applied the previous discovery procedure to the discrepancy between the proposed composite and fresh observations. The correction can add up to 64 states. No exception length, pattern or failure location is supplied. The alternative starts from zero and learns the entire response.

Both approaches receive up to 512 probes. Reuse spends 48 on the original proposal and up to 464 on further learning. Starting over has all 512 for learning. New probes get 21 independent readings apiece. We screen 128 random histories. When a prediction fails, the [revision learner](discovery_revise.py) looks for the first failing prefix and groups states by their answers to continuations. Independent validation checks a proposed change. When the screen reveals no discrepancy the prior survives without another validation step. An incomplete search leaves the case open and uses its starting prediction for the forced score.

| Task | Exact with previous proposal | Exact from zero |
|---|---:|---:|
| New combinations | 98 / 100 | 32 / 100 |
| Familiar behavior with one rare exception | 59 / 100 | 1 / 100 |
| Unrelated random process | 4 / 100 | 76 / 100 |

In the rare condition the model learned 59 exact corrections and left 25 cases open. The remaining 16 passed the screen without a revision. Each of those 16 retained a wrong rule. The earlier targeted audit would have revealed the exception. That knowledge was deliberately withheld here.

## Learning when to start over

The [third experiment](reuse_route.py) uses the 300 previous outcomes as training feedback. We supplied a family of possible thresholds. The learner compared all 26 policies, from always starting over to always reusing, based on how many clean later bits each policy would have predicted correctly. The best cutoff was three misses on 24 checks. This decision is separate from the one-miss limit for accepting a proposal without further learning. The cutoff allows a promising but imperfect memory to be repaired. It never sees a task type or an exactness verdict as input.

For evaluation we generated 300 new target behaviors on seeds 71 through 75. They differ from every stored rule, its inverse, earlier target and other target in this new batch. Both alternatives now spend the same 48 initial probes, and both have up to 464 additional probes. We froze the decision before replaying each alternative on a separate copy. The recorded learned strategy charges only for its chosen path. Earlier task results used to select the threshold are excluded from this final score.

| Fresh tasks | Chose reuse | Exact | Wrong and accepted | Unresolved |
|---|---:|---:|---:|---:|
| New combinations | 99 | 99 | 0 | 1 |
| Rare exceptions | 98 | 54 | 22 | 24 |
| Unrelated processes | 12 | 68 | 2 | 30 |

Each row has 100 trials. The comparison at the top uses these rows, including 128 fresh sequences of 65 to 88 actions per trial. The learned strategy correctly predicted 36,862 of 38,400 clean bits. Its decision rule optimizes predictions, so fewer incorrect commitments or a lower probe budget might favor a different threshold. The numbers describe a particular distribution of synthetic tasks. No memory bank updates take place during evaluation.

## Reproduce

Use Python 3.12 with NumPy 2.3.5 from the repository root. The [saved bank](reuse-results/bank.json) is sufficient. All commands below run on CPU.

~~~sh
python binary/reuse_bench.py --out runs/reuse
python binary/reuse_revise.py --out runs/reuse
python binary/reuse_route.py --out runs/reuse
python binary/reuse_verify.py --out runs/reuse
python binary/reuse_followup_verify.py --out runs/reuse
python -m unittest discover -s binary -v
~~~

To rebuild the bank from the previous study, first follow its [reproduction steps](DISCOVERY.md#reproduce), then compare a local extraction with the frozen copy.

~~~sh
python binary/reuse_bank.py --source runs/discovery --out runs/reuse/bank.json
cmp runs/reuse/bank.json binary/reuse-results/bank.json
~~~

Both complete runs produced identical files. The [initial verifier](reuse_verify.py) independently replays combination selection using bit sets and checks the 500 trials. The [follow-up verifier](reuse_followup_verify.py) checks the remaining 600 evaluations, including the fresh target exclusions and threshold choice.

## Optional GPU scale test

The [full RTX 4090 run](reuse-results/scale.json) found **5.78 times as many false passes** with the larger memory bank when the model checked itself against the same answers it used to choose a rule. On independent checks, just one selected rule passed across the two banks. Every answer in this experiment was random.

| Stored rules | Candidates | Passes on fitting data | Passes on fresh data |
|---|---:|---:|---:|
| 49 recurring | 11,860 | 2,434 / 327,680 (0.743%) | 0 / 327,680 |
| All 139 | 96,190 | 14,058 / 327,680 (4.290%) | 1 / 327,680 |

The [scale script](reuse_scale.py) used the same 65,536 episodes per bank on each seed from 91 through 95. Each episode selects the lowest-error rule on 24 labels and permits one error in 24 checks. The fresh check uses 24 new labels. A fixed prediction passes by chance with probability 25 / 16,777,216, or about 0.49 expected passes per bank across this run. One pass occurred on seed 95. These counts give little evidence for a difference between the banks under independent validation.

The full run at [bd676ca](https://github.com/trapperl/causal-spectrum/commit/bd676ca1e8051186db35f69c56f8068d3d909e07) took 8.123 seconds with 136 MiB peak CUDA memory reserved by PyTorch. Each dot product sums 24 signed unit values, all exactly representable in float32. The full run verified 16 winners per seed per bank against integer search. The JSON field `cpu_gpu_checks` is zero because only CUDA smoke mode compares every selected candidate ID with NumPy.

The [result commit](https://github.com/trapperl/causal-spectrum/commit/f7a9fa05988ded6516c74a7443d2900bd2fffa31) records a separate full CPU recomputation matching every reported count. A second CPU replay during the bias study also matched every per-seed result and aggregate in the saved JSON. Those comparisons establish count agreement. The full run did not save individual winner IDs.

On CPU smoke seed 90, the fitting counts were 9 and 40 out of 1,024, with no fresh passes. To reproduce, use separate output directories. The CUDA commands require the [GPU environment](../COMPUTE.md). Each invocation writes `summary.json`.

~~~sh
python binary/reuse_scale.py --device cpu --smoke --out runs/reuse-reference
python binary/reuse_scale.py --device cpu --out runs/reuse-full-cpu
python binary/reuse_scale.py --device cuda --smoke --out runs/reuse-smoke
python binary/reuse_scale.py --device cuda --out runs/reuse-scale
~~~
