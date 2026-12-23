# 077 · Shrink the text model, then give it more text

**Yes. Both required checks passed.** Storing only the votes that are not zero made the 074 model 28 times smaller, from 150 MB to 5.3 MB, with identical answers. Training on 16 times more text then cut the loss by 0.37 bits per byte.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can the 074 model be stored in a tenth of the space?** | At least ten times smaller, with identical answers | 28.2 times smaller | Met |
| **Does more text help?** | Loss reduction, all text against 1/16 | +0.372 ± 0.008 bits | Supported |
|  | Original documents only, no requirement | +0.383 ± 0.011 bits | Supported |
|  | Added documents only, no requirement | +0.360 ± 0.012 bits | Supported |
| **On 074's own documents, does all text beat the 074 fit?** | Gain of all text over the 074 fit, no requirement | −0.032 ± 0.007 bits | **Adverse** |

Loss measures how surprised the model was by the real next byte. Reductions are averaged over equally weighted documents, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/077-sparse-bytes.md) · [Design](../../binary/SCALE-UP.md)

## What to notice

- **Shrinking cost nothing in accuracy.** All 256 scores matched on all 163,853 test positions. Predicting was somewhat slower on the CPU, because it has to search for each entry.
- **More text helped every time**, on all 20 documents. The gains got smaller with each doubling, but had not stopped.
- **More text from other topics hurt slightly on 074's own documents.** The 074 fit learned only from closely related files. On those, it beat the large fit by 0.032 bits on all ten. On the added documents the large fit was far better.
- **Six bytes leave a lot open.** Even with perfect memory of its own training text, a six-byte model could get only about 72% right there.
- **The largest model is still small**: 17.9 MB for 3.57 million examples.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–075. This batch asks what happens when it gets more to work with.

It always uses the six previous bytes, the positions found in 074. Text is raw bytes from this project's public documents.

1. **Shrink.** Rebuild the 074 model from the same 610,190 examples, then store it in a compact form that keeps only the votes that are not zero. Check that every score is identical.
2. **Grow.** Add 233 more documents from the same repository, for 3,567,005 training examples. Train separate models on 1/16, 1/8, 1/4, 1/2 and all of them, each larger set containing the smaller.

Testing used 20 documents never trained on: the 10 from 074 and 10 more from the added set. At every step the model was given the real previous bytes.

## Scores

**Loss at each size, bits per byte.** Lower is better.

| Training | Examples | Stored bytes | Original documents | Added documents | Right first guess, all | Loss on new contexts, original | Loss on new contexts, added |
|---|---:|---:|---:|---:|---:|---:|---:|
| 074 fit, compact | 610,190 | 5,325,634 | 1.971 | 2.416 | 59.02% | 2.897 | 3.903 |
| 1/16 | 222,937 | 3,207,604 | 2.387 | 2.064 | 58.99% | 3.390 | 3.289 |
| 1/8 | 445,875 | 5,068,314 | 2.250 | 1.937 | 60.64% | 3.233 | 3.111 |
| 1/4 | 891,751 | 7,850,944 | 2.144 | 1.836 | 61.73% | 3.118 | 2.975 |
| 1/2 | 1,783,502 | 11,976,194 | 2.062 | 1.758 | 62.67% | 3.001 | 2.850 |
| All | 3,567,005 | 17,921,034 | 1.997 | 1.701 | 63.52% | 2.901 | 2.740 |

New contexts are the 11,581 original and 7,412 added positions whose six bytes never came up even in the largest training set. The same positions are used at every size.

**Gain of all text over each smaller size**, averaged over 20 documents

| Against | All 20 | Original 10 | Added 10 |
|---|---:|---:|---:|
| 074 fit, compact | +0.339 ± 0.087 | −0.032 ± 0.007 | +0.711 ± 0.038 |
| 1/16 | +0.372 ± 0.008 | +0.383 ± 0.011 | +0.360 ± 0.012 |
| 1/8 | +0.242 ± 0.006 | +0.251 ± 0.009 | +0.234 ± 0.009 |
| 1/4 | +0.140 ± 0.004 | +0.145 ± 0.006 | +0.135 ± 0.006 |
| 1/2 | +0.061 ± 0.002 | +0.065 ± 0.004 | +0.057 ± 0.003 |

**Each doubling.** Loss reduction from each size to the next, averaged over 20 documents: 1/16 to 1/8 0.129, 1/8 to 1/4 0.102, 1/4 to 1/2 0.079, 1/2 to all 0.061 bits. Every step helped, and each helped less than the one before.

**How much six bytes can tell.** This counts training examples whose six preceding bytes were followed by more than one byte. Always guessing the most common follower would get the share shown right, on the training text itself.

| | Six-byte contexts | With more than one follower | Best possible on its own training text |
|---|---:|---:|---:|
| 074 training | 154,580 | 30,577 | 76.49% |
| All training | 512,356 | 110,559 | 72.10% |

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| 074 fit, original layout | 149,988,917 | 309,892 | 623.1 ms | 34.0 ms | 299.7 ms | 78.2 ms |
| 074 fit, compact | 5,325,634 | 309,892 | 128.6 ms | 23.1 ms | 364.4 ms | 125.1 ms |
| 1/16 | 3,207,604 | 201,990 | 44.2 ms | 5.8 ms | 349.9 ms | 106.4 ms |
| All | 17,921,034 | 998,219 | 859.7 ms | 165.5 ms | 506.7 ms | 158.2 ms |

No positions were chosen in this study. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `12bb1ea87358a23682df3862cdaee7baac484ae1` |
| Tests | All 79 passed, 27 shared, 27 from 073–075 and 25 new, none skipped |
| Smoke check | 53,025,244 integer votes identical on CPU and GPU, reference digest matched, 54 s estimated for the full stage |
| CPU and GPU comparison | All 7 trained models were identical, and so were all 271,176,715 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17699800 for smoke, 17700000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 10.41 s for the full stage, 23 s in all including tests and review |
| Peak memory | 1,162 MiB CUDA reserved, 1,712 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- All documents come from one project. Files in a series share wording, so this says little about other writing.
- The positions were fixed at the last six bytes. The learner did not choose again with more data.
- This is not a comparison with attention or any neural network.
- The added documents differ in topic from the original ten, so the two groups are not interchangeable.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
