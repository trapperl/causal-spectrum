# 087 · Can training support tell us when to trust a longer byte match?

**Yes. All four required checks passed.** Mixing the six- and twelve-byte predictions, with more weight on the longer one when it had been seen more often in training, beat both on all 24 new reports. Against a simple fixed mix, the result is split: better on the reports and worse on the other documents.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it beat both single lengths?** | Loss reduction over six bytes, new reports | +0.0473 ± 0.0046 bits | Supported |
|  | Loss reduction over twelve bytes, new reports | +0.1521 ± 0.0064 bits | Supported |
| **Does it hold up on unseen text?** | Lower bound over six bytes above −0.02, unseen report text | +0.022 bits | Met |
| **Does it hold up on other documents?** | Lower bound over six bytes above −0.02, other documents | +0.018 bits | Met |
| **Is using training support better than a fixed mix?** | Loss reduction over a fixed one-quarter mix, new reports, separate | +0.0100 ± 0.0017 bits | Supported |
|  | The same on other documents, reported but not required | −0.0066 ± 0.0010 bits | **Adverse** |

Loss is in bits per byte, ± one standard error. New reports are 24 files, each its own unit. Other documents are the 11 groups from 083. The lower bound is the gain minus two standard errors. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/087-adaptive-confidence.md) · [Design](../../binary/ADAPT.md)

## What to notice

- **Mixing fixes the problem from 085.** The twelve-byte model alone was worse than six. A mix beat both, on every report and every document group.
- **Most of the gain comes from mixing at all.** A fixed one-quarter mix already cut the loss by 0.037 bits on the reports. Using training support added 0.010 more.
- **On other documents the fixed mix was better.** The support-based mix lost to it by 0.0066 bits, in 10 of 11 groups. On unseen report text the two were too close to call. The support-based weights may suit text that resembles the training prose.
- **The mix also guessed right more often** than six bytes alone, 65.25% against 63.90% on the reports.
- **Nothing new was learned.** The weights come from counts the model already stored. No extra tables were added.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–086.

This reuses 085's expanded prose model, rebuilt exactly. It trained on 419 project documents, 4,273,992 examples. Each prediction combines a six-byte and a twelve-byte version, both after the same boost from the 083 reader, which can copy a byte from up to 256 bytes back.

| Method | How the two are combined |
|---|---|
| Six bytes | Six-byte prediction only |
| Twelve bytes | Twelve-byte prediction only |
| Fixed mix | Three parts six bytes to one part twelve bytes, always |
| Support-based mix | More weight on twelve bytes the more often its longest matching context appeared in training. A context seen only once gets no weight. One seen 17 times or more gets two thirds |

The weighting rule was fixed in advance. Test documents were opened only after training, and each prediction used the real previous bytes.

## Scores

**Loss in bits per byte**, lower is better. All four use the same reader.

| Method | New reports | Unseen report text | Other documents | Right first guess, new reports | Right first guess, other documents |
|---|---:|---:|---:|---:|---:|
| Six bytes | 1.8511 | 1.9318 | 1.8164 | 63.90% | 63.05% |
| Twelve bytes | 1.9548 | 2.0896 | 1.9971 | 65.13% | 63.66% |
| Fixed mix, one quarter twelve | 1.8139 | 1.9088 | 1.7891 | 65.17% | 63.86% |
| **Support-based mix** | 1.8028 | 1.9073 | 1.7961 | 65.25% | 63.70% |

**All paired comparisons**, loss reduction in bits. Positive favors the first one named.

| Comparison | New reports, 24 | Outcome | Unseen report text | Outcome | Other documents, 11 groups | Outcome | Other documents, unseen | Outcome |
|---|---:|---|---:|---|---:|---|---:|---|
| Support-based over six | +0.0473 ± 0.0046 | Supported | +0.0258 ± 0.0021 | Supported | +0.0202 ± 0.0011 | Supported | +0.0189 ± 0.0011 | Supported |
| Support-based over twelve | +0.1521 ± 0.0064 | Supported | +0.1802 ± 0.0047 | Supported | +0.2067 ± 0.0026 | Supported | +0.2086 ± 0.0025 | Supported |
| Support-based over fixed | +0.0100 ± 0.0017 | Supported | +0.0012 ± 0.0009 | Inconclusive | −0.0066 ± 0.0010 | **Adverse** | −0.0071 ± 0.0010 | **Adverse** |
| Fixed over six | +0.0373 ± 0.0035 | Supported | +0.0246 ± 0.0024 | Supported | +0.0269 ± 0.0013 | Supported | +0.0261 ± 0.0012 | Supported |
| Twelve over six | −0.1047 ± 0.0106 | **Adverse** | −0.1544 ± 0.0064 | **Adverse** | −0.1864 ± 0.0034 | **Adverse** | −0.1897 ± 0.0032 | **Adverse** |

**How often the longer match had been seen in training**, at the deepest matching length from 7 to 12 bytes

| Times seen | Weight on twelve bytes | New reports | Other documents |
|---|---|---:|---:|
| No match beyond six bytes | 0 | 24.8% | 18.4% |
| Seen once | 0 | 23.3% | 26.8% |
| 2–4 times | 1/9 to 3/11 | 20.3% | 24.0% |
| 5–16 times | 4/12 to 15/23 | 13.7% | 18.8% |
| 17 or more | 16/24 = 2/3 | 17.8% | 12.0% |

Unseen text means the 32 bytes ending at the target appear in no training file: 191,584 of 206,579 report bytes and 148,058 of 149,109 bytes in the other documents.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Six- and twelve-byte model | 148,673,524 | 11,924,348 | 3,965.8 ms | 288.4 ms | 2,197.2 ms | 1,344.3 ms |
| Reader | 40,538 | 2,528 | 725.5 ms | 122.8 ms | 0.3 ms | 0.8 ms |
| Reader, four times the training | 52,570 | 3,280 | 4,232.8 ms | 560.5 ms | 0.4 ms | 0.8 ms |

Reading training support and mixing added 1.76 s on the CPU and 1.87 s on the GPU over all 355,688 test bytes, plus 0.73 s for the reader's choice of byte. No positions were chosen in this study. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `1be5d7ddc0e91e57e6970580bab61908a9abc929` |
| Tests | All 182 passed, 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084, 28 from 085–086 and 27 new, none skipped |
| Smoke check | 33,134,592 integer votes identical on CPU and GPU, reference digest matched, 82 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 182,128,640 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18699800 for smoke, 18700000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 22.83 s for the full stage, 37 s in all including tests and review |
| Peak memory | 2,834 MiB CUDA reserved, 3,118 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- These test documents were already used in 083 and 085, so this is a follow-up on a known benchmark.
- All text comes from one project.
- The weighting rule was chosen in advance by people. The study does not show it is the best rule.
- These are next-byte tests with the real history. They do not measure free writing.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
