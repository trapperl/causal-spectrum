# 085 · How much do additional training text and longer exact contexts help?

**Partly. More prose helped a lot, but a longer context made predictions worse.** Adding project prose cut the loss on new reports by 0.37 bits per byte. Remembering twelve bytes instead of six raised the loss everywhere. Two of five required checks failed, so the overall result is **not met**.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does more prose help?** | Expanded over original prose, six bytes, new reports | +0.369 ± 0.031 bits | Supported |
| **Does a longer exact context help?** | Twelve over six bytes, expanded prose, new reports | −0.105 ± 0.011 bits | **Adverse** |
| **Do both together beat the old model?** | Expanded twelve over original six, new reports | +0.265 ± 0.040 bits | Supported |
|  | The same, only on text not seen in training | +0.159 ± 0.031 bits | Supported |
| **Does it carry over to other documents?** | Same comparison on the other documents, lower bound above −0.02 bits | −0.165 bits | **Not met** |
| **Does adding Python code help?** | Mixed over expanded prose, twelve bytes, new reports, separate | −0.018 ± 0.002 bits | **Adverse** |

Loss is in bits per byte, ± one standard error. New reports are 24 files, each its own unit. Other documents are the 11 groups from 083. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/085-language-scale.md) · [Design](../../binary/EXPAND.md)

## What to notice

- **More prose was the big win.** On new reports, loss fell from 2.245 to 1.851 bits per byte, on all 24 reports. The added prose is older requests and results from the same project, so it is close to the test reports in style.
- **Twelve bytes made the model overconfident.** It guessed right more often (on new reports 65.13% against 63.90%), but its loss was worse, on 22 of 24 reports and all 11 document groups. That pattern suggests it is too sure of itself when it is wrong.
- **The combined check passed only because of the extra prose.** Expanded twelve beat original six on reports, but by less than expanded six alone. On the other documents it was clearly worse.
- **Python code had opposite effects.** It hurt on the reports, and helped a little on the other documents. Those documents describe the project's JEPA work, and the added code includes the matching JEPA Python files. Shared names may explain this, but the run cannot show it.
- **Exact context sizes grow fast.** The twelve-byte tables were about seven times the size of the six-byte part, for example 149 MB against 20 MB for expanded prose.
- **Free writing stayed readable in form.** Output was almost all printable, and seldom copied 32-byte blocks from training. Only the two models trained with Python produced long repeats of one character, up to 43, and repeated 32-byte stretches.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–084.

The model counts which byte followed each recent context, like the 077 model. Here each model stores both a six-byte and a twelve-byte version, and the six-byte part of the original model matched 077 exactly. The 083 reader, which can copy a byte from up to 256 bytes back, was added on top, unchanged.

| Training set | Files | Examples |
|---|---:|---:|
| Original prose, as in 077 | 294 | 3,567,005 |
| Plus older project requests, results and documents | 419 | 4,273,992 |
| Plus the project's Python files, read as text | 1,577 | 11,117,213 |

Each larger set contains the smaller. Training files were only read as bytes, never run. Test documents were opened only after training. Each prediction was given the real previous bytes.

## Scores

**Loss in bits per byte**, lower is better. All rows use the reader from 083 unless marked.

| Training | Context | New reports | New reports, unseen text | Other documents | Right first guess, new reports | Right first guess, other documents |
|---|---|---:|---:|---:|---:|---:|
| Original prose | 6 bytes | 2.474 | 2.511 | 1.911 | 53.53% | 61.45% |
| Original prose | 12 bytes | 2.681 | 2.729 | 2.121 | 54.04% | 61.80% |
| Original prose | 6 bytes + reader | 2.245 | 2.264 | 1.855 | 58.10% | 62.72% |
| Original prose | 12 bytes + reader | 2.418 | 2.446 | 2.045 | 58.12% | 63.14% |
| Expanded prose | 6 bytes | 1.980 | 2.072 | 1.867 | 60.99% | 62.00% |
| Expanded prose | 12 bytes | 2.118 | 2.269 | 2.067 | 62.38% | 62.42% |
| Expanded prose | 6 bytes + reader | 1.851 | 1.932 | 1.816 | 63.90% | 63.05% |
| Expanded prose | 12 bytes + reader | 1.955 | 2.090 | 1.997 | 65.13% | 63.66% |
| Prose and Python | 6 bytes | 2.032 | 2.119 | 1.901 | 60.53% | 61.76% |
| Prose and Python | 12 bytes | 2.135 | 2.286 | 2.046 | 62.29% | 62.86% |
| Prose and Python | 6 bytes + reader | 1.902 | 1.977 | 1.853 | 63.47% | 62.83% |
| Prose and Python | 12 bytes + reader | 1.972 | 2.107 | 1.982 | 65.06% | 63.99% |

New reports are the 24 study reports 061–084, 206,579 bytes. Other documents are the 22 files first used in 083, 149,109 bytes. Unseen text means the 32 bytes ending at the target appear in no training file: 191,584 of the report bytes.

**All paired comparisons**, loss reduction in bits. Positive favors the first one named.

| Comparison | New reports, 24 | Outcome | Unseen text | Outcome | Other documents, 11 groups | Outcome |
|---|---:|---|---:|---|---:|---|
| Expanded over original, 6 bytes | +0.369 ± 0.031 | Supported | +0.314 ± 0.028 | Supported | +0.031 ± 0.003 | Supported |
| 12 over 6 bytes, expanded | −0.105 ± 0.011 | **Adverse** | −0.154 ± 0.006 | **Adverse** | −0.186 ± 0.003 | **Adverse** |
| 12 over 6 bytes, expanded, no reader | −0.139 ± 0.011 | **Adverse** | −0.193 ± 0.007 | **Adverse** | −0.204 ± 0.004 | **Adverse** |
| 12 over 6 bytes, original | −0.175 ± 0.004 | **Adverse** | −0.185 ± 0.005 | **Adverse** | −0.196 ± 0.004 | **Adverse** |
| 12 over 6 bytes, with Python | −0.071 ± 0.011 | **Adverse** | −0.126 ± 0.007 | **Adverse** | −0.132 ± 0.004 | **Adverse** |
| Expanded 12 over original 6 | +0.265 ± 0.040 | Supported | +0.159 ± 0.031 | Supported | −0.156 ± 0.005 | **Adverse** |
| Python added, 12 bytes | −0.018 ± 0.002 | **Adverse** | −0.018 ± 0.002 | **Adverse** | +0.018 ± 0.004 | Supported |
| Python added, 6 bytes | −0.052 ± 0.002 | **Adverse** | −0.046 ± 0.002 | **Adverse** | −0.036 ± 0.003 | **Adverse** |
| Reader over none, 6 bytes, expanded | +0.124 ± 0.008 | Supported | +0.135 ± 0.008 | Supported | +0.036 ± 0.002 | Supported |
| Reader over none, 12 bytes, expanded | +0.158 ± 0.008 | Supported | +0.173 ± 0.009 | Supported | +0.054 ± 0.003 | Supported |

**Free writing check.** Each model wrote 1,024 bytes after each of three made-up prompts, feeding back its own output. Only counts were kept, never the text. Totals over the three prompts.

| Training | Context | Valid text encoding | Printable | Distinct characters, average | Longest repeat of one character | Repeated 32-byte stretches | 32-byte blocks found in training | Bytes per second |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original prose | 6 bytes | 2 of 3 | 99.7% | 66 | 3 | 0 | 0 of 96 | 8,194 |
| Original prose | 12 bytes | 3 of 3 | 99.7% | 62 | 3 | 0 | 2 of 96 | 5,005 |
| Expanded prose | 6 bytes | 2 of 3 | 99.5% | 72 | 4 | 0 | 0 of 96 | 8,135 |
| Expanded prose | 12 bytes | 3 of 3 | 99.5% | 67 | 3 | 0 | 1 of 96 | 4,847 |
| Prose and Python | 6 bytes | 1 of 3 | 99.5% | 71 | 38 | 9 | 0 of 96 | 8,277 |
| Prose and Python | 12 bytes | 3 of 3 | 99.9% | 63 | 43 | 11 | 5 of 96 | 4,650 |

These counts check for broken or looping output. They do not measure whether the writing makes sense.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Original prose, 6 and 12 bytes | 133,837,614 | 10,739,684 | 3,621.7 ms | 346.6 ms | 2,688.1 ms | 1,311.4 ms |
| Expanded prose, 6 and 12 bytes | 148,673,524 | 11,924,348 | 4,202.6 ms | 270.2 ms | 3,059.8 ms | 1,648.9 ms |
| Prose and Python, 6 and 12 bytes | 315,343,254 | 25,445,559 | 13,637.2 ms | 525.7 ms | 3,363.3 ms | 1,702.3 ms |
| Reader | 40,538 | 2,528 | 840.4 ms | 132.5 ms | 0.3 ms | 0.7 ms |
| Reader, four times the training | 52,570 | 3,280 | 4,297.5 ms | 655.7 ms | 0.4 ms | 1.0 ms |

Stored bytes include both context lengths. The six-byte parts alone take 17,921,034, 19,707,034 and 44,877,404 bytes. Learning times cover both lengths together. Choosing what the reader copies and adding boosts took a further 2.10 s on the CPU. No positions were chosen in this study. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `dc056b93f3f879fd122eed01771405b27d1f69bc` |
| Tests | All 155 passed, 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082, 20 from 083–084 and 28 new, none skipped |
| Smoke check | 99,371,008 integer votes identical on CPU and GPU, reference digest matched, 113 s estimated for the full stage |
| CPU and GPU comparison | All 5 trained models were identical, and so were all 546,353,152 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18499800 for smoke, 18500000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 55.34 s for the full stage, 69 s in all including tests and review |
| Peak memory | 2,838 MiB CUDA reserved, 3,118 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- All text comes from one project. The new reports were written in a fixed style, which suits a model trained on earlier reports.
- The Python arm changes the kind of text as well as the amount, so its effect cannot be split between the two.
- The free writing check is mechanical. It does not judge meaning.
- With only 11 groups for the other documents, their standard errors are rough.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
