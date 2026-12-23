# Can a binary model invent a missing explanation?

**The learner constructed new rules that matched all possible action sequences in 477 of 479 structured simulations where every old explanation was inadequate.** A different test with random transition tables produced 82 exact new rules in 97 genuinely new cases. Noisy examples of known behavior led to zero new rules in 120 controls.

Here, an explanation is an executable model of what the sensor will do next. Several distinct mechanisms can have exactly the same observable behavior. The results support discovery of predictive structure within a supplied family of models. They do not establish unique physical causes.

[Initial results](discovery-results/discovery.json) · [Follow-up](discovery-results/revision.json) · [Learner](discovery_policy.py) · [Reproduce](#reproduce)

## A hidden switch

In world 11, context 0, the earlier model has three explanations for the sensor readings. Each one predicts the same future after C as after CBB. The observed futures disagree.

| History | Ones in 11 noisy readings | Next experiment | Ones after that action | Learned clean prediction after A |
|---|---:|---|---:|---:|
| C | 10 | A | 0 | 0 |
| CBB | 10 | A | 8 | 1 |

The learner split two histories that looked identical into different memory states. It discovered that trying A distinguishes them. Its correction has four states. State 0 is the reset state. The last column says when to invert the predicted sensor bit from the earlier input-reversal explanation.

| Learned state | After A | After B | After C | Invert prediction |
|---|---:|---:|---:|---|
| 0 | 0 | 0 | 1 | No |
| 1 | 2 | 0 | 1 | No |
| 2 | 2 | 2 | 3 | Yes |
| 3 | 0 | 2 | 3 | Yes |

A human interpretation is that C arms a switch, B disarms it and A toggles its value only when armed. The model produced a transition table. The names and physical interpretation are ours. On 128 new long sequences the strongest old explanation chosen by validation got 67 right. The learned rule got 128 right. The [independent verifier](discovery_verify.py) also found no counterexample of any length.

## How a hypothesis is generated

The [probe experiment](PROBES.md) supplied three alternatives, a real world change, reversed sensor outputs and reversed sensor inputs. This experiment reuses the learned action operators, sensor tables and two possible initial memories. For each old prediction the learner asks whether the sequence of discrepancies has a compact memory of its own. A proposed explanation has the form

$$
\hat y(w)=h_j(w)\oplus r(q(w)),\qquad q(wa)=T(q(w),a).
$$

Here $w$ is the history of actions, $h_j$ is an old explanation, and the unknown table $T$ describes how memory changes after action $a$. The bit $r$ tells the learner when to flip the old answer. The hypothesis class, three actions, ability to reset, search procedure and size limits are supplied. The memory states, transitions, output bits, distinguishing continuations and choice of old predictor are inferred separately in each simulation.

The [context equivalence argument](../docs/context.md) gives a practical construction. Two histories can share a state as long as every continuation tested so far predicts the same correction. The learner begins with the present reading and groups equivalent histories. When a proposed rule fails on a short sequence, it traces the error to a pair of merged histories and adds a continuation that separates them. It expands those groups under each action and repeats. The search never sees the hidden mechanism, state count or cause labels.

This is related to Dana Angluin's [learning from queries and counterexamples](https://doi.org/10.1016/0890-5401(87)90052-6). Our implementation searches a finite set of noisy probes for counterexamples. Only the evaluator can check agreement on all sequences, after the model is frozen.

## Blind test and controls

We fixed the [learner](discovery_policy.py) before inspecting the separately authored [hidden mechanisms](discovery_box.py). The simulator includes a switch, a bounded counter, an armed switch and a three-bit delay line. The learner has no list of these rules. It assumes an additional finite memory can modify an earlier binary output. In the structured test every hidden process fits within the supplied eight-state limit.

The [benchmark](discovery_bench.py) samples 24 prior probe contexts in each of five worlds. It uses the earlier top estimate as a controlled starting condition, two reversible actions and one physical reference action. The simulator resets between sequences. One of the earlier three explanations supplies the underlying signal, with the hidden process determining when that signal reverses. Action roles and mechanism settings vary. All conditions reuse the same 120 contexts and share some noise draws. They are paired synthetic tests.

1. The model sees every sequence of length zero through five. It can request further distinguishing contexts up to length 12. Each probe has 11 readings with independent 10% errors.
2. It compares candidate rules on 96 sequences of lengths 13 to 16, each measured five times. The score charges one point per validation error and two per state of a new correction. An existing explanation incurs no state charge. More than eight validation errors for the selected candidate leaves the case unresolved.
3. After selection, 128 sequences per case of lengths 23 through 42 test prediction of the underlying clean response. On unresolved cases the forced forecast uses the best old validation choice. The exact check compares all reachable pairs of simulator and predictor states. A mismatch supplies a shortest counterexample. If all reachable pairs agree, every finite sequence has the same response in the two machines.

The four structured groups required 181,238 discovery sequences plus 46,080 validation sequences, or 2,224,018 noisy bit readings. The approach relies on abundant, repeatable experiments. It has yet to demonstrate comparable performance on a single real-time stream.

## Results

| Hidden process | Contexts | Required new behavior | Exact new rules | Exact forecasts on sampled long sequences |
|---|---:|---:|---:|---:|
| Switch | 120 | 119 | 118 | 15,360 / 15,360 |
| Bounded counter | 120 | 120 | 120 | 15,360 / 15,360 |
| Armed switch | 120 | 120 | 119 | 15,307 / 15,360 |
| Delay line | 120 | 120 | 120 | 15,360 / 15,360 |
| **Four structured groups** | **480** | **479** | **477** | **61,387 / 61,440** |
| Random transition tables | 120 | 97 | 82 | 15,285 / 15,360 |

One switch configuration was already equivalent to an old explanation. The model kept that explanation. Of the two structured failures, one armed switch remained open. The other passed all 128 long tests but failed on the short sequence AB. In 24 of the 480 structured cases the selected old component differed from the simulator's underlying one even though the combined predictions were exactly right. This is why behavioral equivalence and causal identification are different claims.

For the random machines we drew two to seven states and sampled the transitions and outputs without filtering. Some hidden states were unreachable or redundant. Twenty-three trials were equivalent to old explanations. Of the 97 genuinely new cases, 82 received exact new rules. Four inexact solutions passed every sampled long test.

| Predictor on the four structured groups | Correct out of 61,440 | Accuracy |
|---|---:|---:|
| Best of the three earlier explanations on validation | 35,880 | 58.40% |
| Group by current outputs of all three earlier models | 36,099 | 58.75% |
| Correct the earlier answer using the last two actions | 38,261 | 62.27% |
| Discovered memory with old fallback when open | 61,387 | 99.91% |

In 120 ordinary-noise controls the model kept old explanations in all 120. When each distinct action sequence received an independent random answer, the model left all 120 cases open. Forced forecasts in that condition achieved 49.71%. This control tests a lack of useful regularity across sequences. The threshold and state limit are experimental choices.

## A mechanism that arrived too late

One hidden effect reversed the signal only after at least 17 actions. No discovery or validation sequence was long enough to reveal it. The correction also needed 18 states, beyond the original limit. All 120 cases retained an old explanation. All **15,360** long forecasts were wrong.

We designed a [follow-up](discovery_revise.py) after observing this failure. It starts from the earlier selected predictor, screens 12 new sequences of lengths 20 through 47 and reopens a case on disagreement. The learner searches prefixes for a failure, uses suffixes of that prefix as distinguishing tests, and expands the new state table. It can use 32 states, with 21 readings per new probe. Acceptance allows at most three errors on 48 extra validation sequences. We changed the evidence budget, search and capacity together, so this comparison cannot isolate any one change.

| Follow-up group | Exact after revision | New test sequences correct before | Correct after |
|---|---:|---:|---:|
| Original onset at 17 | 120 / 120 | 1,902 / 14,495 | 14,495 / 14,495 |
| Additional onsets from 18 through 29 | 120 / 120 | 3,043 / 14,501 | 14,501 / 14,501 |

Every final test sequence was absent from the earlier discovery, validation, test and revision logs for that case. The follow-up kept all 120 known cases and left all 120 unstructured controls open. Its successful delayed rules were expensive, with 254,345 probe sequences across those 240 fits. A useful next test is whether actively choosing probes can recover the same rules with a much smaller budget.

## Reproduce

Use Python 3.12 and NumPy 2.3.5 from the repository root. The saved binary checkpoints are sufficient.

~~~sh
python binary/discovery_bench.py --out runs/discovery
python binary/discovery_revise.py --out runs/discovery
python binary/discovery_verify.py --out runs/discovery
python -m unittest discover -s binary -v
~~~

The repository stores aggregate results. The commands regenerate the model tables, probe counts and test forecasts in compressed JSON Lines. Two runs gave identical files. The evaluator's [graph comparison](discovery_equiv.py) is separate from learning. The verifier uses physical coordinates and a second graph traversal to check the forecasts, exactness claims and follow-up tests. The benchmark uses Boolean outcomes and integer decision rules on CPU.
