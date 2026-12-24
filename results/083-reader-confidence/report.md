# 083 · Does a confidence adjustment improve retrieval and text prediction?

**No. It fixed the lookup test but made real text slightly worse.** Trusting well-tested matches more than lucky ones raised retrieval from 96.4% to 100.0%. On new text it predicted a little worse than the original reader, so the overall result is **not met**.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it find the right place more often?** | Both answers right in at least 99% of new pairs | 100.0% | Met |
|  | Gain over the original reader | +3.61 ± 0.29 points | Supported |
| **Does it cope with a damaged question?** | Lower bound against the original above −2 points | −0.23 points | Met |
| **Does it improve prediction on new text?** | Loss reduction over the original reader | −0.0011 ± 0.0003 bits | **Adverse** |
|  | Loss reduction over no memory | +0.0379 ± 0.0024 bits | Supported |
| **Is it better than a simple rule?** | Loss reduction over longest match, separate from the main result | −0.0018 ± 0.0005 bits | **Adverse** |
| **Does four times more training help it?** | Loss reduction over the normal amount, separate | +0.0019 ± 0.0005 bits | Supported |
| **Does it fix what to keep?** | Loss reduction over the original keeper, separate | −0.0010 ± 0.0003 bits | **Adverse** |
|  | Loss reduction over keeping the latest 128 | −0.0233 ± 0.0012 bits | **Adverse** |
|  | Loss reduction over keeping a random 128 | −0.0141 ± 0.0011 bits | **Adverse** |

Loss is in bits per byte on new text, averaged over 11 equally weighted report groups, ± one standard error. Retrieval gains are percentage points over 4,096 made-up pairs. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/083-reader-confidence.md) · [Design](../../binary/FRONTIER.md)

## What to notice

- **The lookup fault from 079 is fixed.** The cautious reader got every new pair right. The original missed 148.
- **That did not carry over to real text.** The cautious reader was worse than the original in 10 of 11 groups. The loss is tiny, 0.0011 bits, but consistent. Old text showed the same.
- **More training also fixed the fault, without the cost.** With four times the examples the original reader got every pair right too, and improved on new text by 0.0016 bits.
- **More training helped with damaged questions, but only for the original reader.** With one letter hidden, it went from 44% to 92% right. The cautious reader fell from 44% to 26%.
- **Passing the damaged-question check means little.** It only required the cautious reader not to be much worse than the original, and both got fewer than half right.
- **The keeper is still broken.** The cautious version was worse than the original keeper, and both did worse than keeping the latest 128 bytes.
- **Two comparisons the runner did not make**, worked out from the published file scores on new text: original reader with four times the training over longest match, +0.0009 ± 0.0008 bits (inconclusive). Full match first over the original reader, +0.00004 ± 0.00003 bits (inconclusive).

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–082.

The reader, keeper and six-byte model are the ones from 079, rebuilt exactly. The reader looks back 256 bytes and picks one to copy. It scores each kind of match by how often copying was right in training.

The original score treats 13 right out of 14 as slightly better than 266 out of 326. The cautious score lowers the rating of anything with few examples, using a standard formula (the lower Wilson score). The strength of the boost was kept the same for every reader. Only the choice of which byte to copy changed.

| Part | What was compared |
|---|---|
| Finding | New made-up pairs, and the same pairs with one letter of the question replaced by "?" |
| Prediction | 22 project documents not used before in these studies, and 079's 20 files again |
| More training | 16,384 against 65,536 example histories, from the same documents |
| Keeping | The same cautious scoring applied to choosing which 128 of 256 positions to keep |

Test documents were opened only after training.

## Scores

**Finding a digit**, both answers right out of 4,096 pairs

| Method | New pairs | One letter of the question hidden | 079's pairs again |
|---|---:|---:|---:|
| Original reader | 3,948 | 1,819 (44.4%) | 3,961 |
| **Cautious reader** | 4,096 | 1,814 (44.3%) | 4,096 |
| Original, but a full 12-byte match goes first | 4,096 | 1,819 (44.4%) | 4,096 |
| Fixed rule: longest match | 4,096 | 3,395 (82.9%) | 4,096 |
| Original reader, four times the training | 4,096 | 3,787 (92.5%) | 4,096 |
| Cautious reader, four times the training | 4,096 | 1,080 (26.4%) | 4,096 |

**Next-byte prediction.** New text is 149,109 bytes in 22 files. Old text is 079's 163,853 bytes in 20 files. Lower bits are better.

| Method | New: bits per byte | New: right first guess | Old: bits per byte | Old: right first guess |
|---|---:|---:|---:|---:|
| No memory (077 model) | 1.9110 | 61.45% | 1.8497 | 63.52% |
| Original reader | 1.8569 | 62.68% | 1.8131 | 64.19% |
| **Cautious reader** | 1.8584 | 62.64% | 1.8145 | 64.17% |
| Original, but a full 12-byte match goes first | 1.8568 | 62.68% | 1.8131 | 64.19% |
| Fixed rule: longest match | 1.8563 | 62.66% | 1.8123 | 64.20% |
| Original reader, four times the training | 1.8546 | 62.72% | 1.8124 | 64.20% |
| Cautious reader, four times the training | 1.8559 | 62.68% | 1.8131 | 64.19% |
| Original keeper, 128 positions | 1.8949 | 61.98% | 1.8400 | 63.74% |
| **Cautious keeper**, 128 positions | 1.8960 | 61.96% | 1.8405 | 63.74% |
| Latest 128 positions | 1.8625 | 62.52% | 1.8165 | 64.12% |
| 128 fixed random positions | 1.8755 | 62.25% | 1.8244 | 63.96% |

**All paired comparisons**, loss reduction in bits. Positive favors the first method named.

| Comparison | New text, 11 groups | Outcome | Old text, 20 files | Outcome |
|---|---:|---|---:|---|
| Original over no memory | +0.0390 ± 0.0024 | Supported | +0.0357 ± 0.0056 | Supported |
| Cautious over original | −0.0011 ± 0.0003 | **Adverse** | −0.0014 ± 0.0003 | **Adverse** |
| Cautious over no memory | +0.0379 ± 0.0024 | Supported | +0.0344 ± 0.0054 | Supported |
| Cautious over full match first | −0.0011 ± 0.0003 | **Adverse** | −0.0013 ± 0.0003 | **Adverse** |
| Cautious over longest match | −0.0018 ± 0.0005 | **Adverse** | −0.0019 ± 0.0006 | **Adverse** |
| Original: four times the training over normal | +0.0016 ± 0.0004 | Supported | +0.0005 ± 0.0004 | Inconclusive |
| Cautious over original, both with four times the training | −0.0009 ± 0.0003 | **Adverse** | −0.0006 ± 0.0005 | Inconclusive |
| Cautious: four times the training over normal | +0.0019 ± 0.0005 | Supported | +0.0013 ± 0.0003 | Supported |
| Cautious keeper over original keeper | −0.0010 ± 0.0003 | **Adverse** | −0.0005 ± 0.0003 | Inconclusive |
| Cautious keeper over latest 128 | −0.0233 ± 0.0012 | **Adverse** | −0.0235 ± 0.0031 | **Adverse** |
| Cautious keeper over random 128 | −0.0141 ± 0.0011 | **Adverse** | −0.0150 ± 0.0032 | **Adverse** |

**The two patterns behind 079's misses.** In 079 a partial match narrowly outranked a full one.

| Training | Pattern | Copies that were right | Original score | Cautious score |
|---|---|---:|---:|---:|
| Normal | Partial match | 13 of 14 | 0.812 | 0.679 |
| Normal | Full 12-byte match | 266 of 326 | 0.811 | 0.769 |
| Four times | Partial match | 44 of 64 | 0.667 | 0.564 |
| Four times | Full 12-byte match | 1,030 of 1,258 | 0.817 | 0.796 |

Scores are out of 1. The reader had seen 2,528 of 4,096 possible patterns with normal training and 3,280 with four times as much.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Six-byte model (077) | 17,921,034 | 998,219 | 891.2 ms | 85.7 ms | 890.8 ms | 612.0 ms |
| Reader | 40,538 | 2,528 | 717.3 ms | 119.8 ms | 0.3 ms | 0.7 ms |
| Reader, four times the training | 52,570 | 3,280 | 4,164.8 ms | 605.2 ms | 0.4 ms | 0.7 ms |
| Keeper | 98,540 | 6,155 | 822.5 ms | 16.8 ms | 2.5 ms | 1.4 ms |

Choosing addresses and adding boosts took a further 4.09 s on the CPU for all ten methods, over both text sets. The cautious scores and lookup tables use extra working memory that is not in the stored sizes. No positions were chosen in this study. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `1fe6ad49a162b5d1f43e6660a30b1df3a364bea6` |
| Tests | All 127 passed, 27 shared, 27 from 073–075, 25 from 076–078, 28 from 079–082 and 20 new, none skipped |
| Smoke check | 8,379,392 integer votes identical on CPU and GPU, reference digest matched, 57 s estimated for the full stage |
| CPU and GPU comparison | All 4 trained models were identical, and so were all 80,265,728 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 18299800 for smoke, 18300000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 14.94 s for the full stage, 25 s in all including tests and review |
| Peak memory | 2,908 MiB CUDA reserved, 3,205 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The fault was already known from 079, so the replay is a check and not new evidence.
- The new documents come from the same project and may share phrases with the training text.
- With only 11 groups, the standard errors on new text are rough.
- All methods still hold and scan the full 256 bytes. No memory was saved.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
