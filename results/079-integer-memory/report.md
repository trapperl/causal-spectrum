# 079 · Does learned retrieval improve next-byte prediction?

**Partly. Looking back helped, but learning what to keep failed.** The learned reader found distant answers and improved prediction on all 20 files. The learned rule for choosing which half of the history to keep did worse than keeping the latest half, and worse than keeping a random half. All three parts had to pass, so the overall result is **not met**.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Can it find something far back?** | Both answers right in at least 80% of pairs | 96.7% | Met |
|  | None right in both with only the latest 128 bytes | 0 of 4,096 | Met |
| **Does that improve next-byte prediction?** | Loss reduction over no memory | +0.0357 ± 0.0056 bits | Supported |
|  | Loss reduction over the shifted address | +0.1474 ± 0.0074 bits | Supported |
| **Can it learn which half to keep?** | Loss reduction over keeping the latest 128 | −0.0230 ± 0.0030 bits | **Adverse** |
|  | Loss reduction over keeping a random 128 | −0.0145 ± 0.0031 bits | **Adverse** |
| **Is learning better than a simple rule?** | Loss reduction over longest match, no requirement | −0.0006 ± 0.0005 bits | Inconclusive |

Loss is in bits per byte, averaged over 20 equally weighted files, ± one standard error. Retrieval used 4,096 made-up pairs. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/079-integer-memory.md) · [Design](../../binary/NEXT.md)

## What to notice

- **Reading further back helped.** Loss fell by 0.036 bits, on all 20 files. First guesses went from 63.52% right to 64.19%.
- **The learned keeper was clearly worse.** It lost to the latest 128 bytes on all 20 files, and to a random 128 on 19. It still beat having no memory.
- **A simple rule did just as well as the learned reader.** Copying after the longest matching text scored about the same on prose, with a difference too small to call. On the made-up pairs the rule was perfect, 4,096 of 4,096, against 3,961.
- **Most of the gain is available close by.** The latest 128 bytes alone gave 0.033 of the 0.036 bits.
- **Where it looks matters.** The same boost from an address shifted by 128 made prediction worse than no memory.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins. It is the same learner as in 070–078.

The 077 model predicts the next byte from the previous six. It was rebuilt exactly and learned from 3,567,005 examples. Two small tables were added:

| Part | What it learns |
|---|---|
| Reader | Looks at the previous 256 bytes and picks one to copy. For each candidate it checks which of the 12 bytes before it match the 12 most recent bytes. It adds votes for the copied byte when the match is strong |
| Keeper | Guesses which bytes will be useful later, from each byte and the one before it. It keeps 128 of 256 |

The longest-match and shifted-address controls use the learned reader's boost and change only which byte is copied.

For the finding test, each made-up history hides two digits after two different keys, one 129 to 244 bytes back and one 16 to 96 back. The question repeats one key. The last six bytes are the same for both questions, so the 077 model alone cannot tell them apart. This scores whether the right place was found, even when the reader would have added no votes.

## Scores

**Next-byte prediction** on 163,853 bytes. Lower bits are better.

| Method | Bits per byte | Right first guess | Predictions boosted | Boosted from more than 128 back |
|---|---:|---:|---:|---:|
| No memory (077 model) | 1.8497 | 63.52% | 0 | 0 |
| Learned reader, all 256 bytes | 1.8131 | 64.19% | 59,057 | 24,119 |
| Fixed rule: longest match, all 256 | 1.8123 | 64.20% | 59,057 | 19,967 |
| Learned reader, address shifted by 128 | 1.9621 | 61.58% | 59,057 | 34,938 |
| Learned reader, latest 128 bytes | 1.8165 | 64.12% | 39,510 | 0 |
| Learned reader, 128 fixed random positions | 1.8244 | 63.96% | 37,357 | 15,123 |
| Learned reader, 128 positions chosen by learned keeper | 1.8400 | 63.74% | 34,899 | 14,622 |

Bits per byte here weights every byte equally. The gains below weight every file equally.

**All paired comparisons** over 20 files

| Comparison | Loss reduction, bits | Files better / worse | Outcome |
|---|---:|---:|---|
| Learned reader over no memory | +0.0357 ± 0.0056 | 20 / 0 | Supported |
| Learned reader over shifted address | +0.1474 ± 0.0074 | 20 / 0 | Supported |
| Learned reader over longest match | −0.0006 ± 0.0005 | 9 / 11 | Inconclusive |
| Learned keeper over latest 128 | −0.0230 ± 0.0030 | 0 / 20 | **Adverse** |
| Learned keeper over random 128 | −0.0145 ± 0.0031 | 1 / 19 | **Adverse** |
| Learned keeper over all 256 | −0.0259 ± 0.0041 | 0 / 20 | **Adverse** |
| Learned keeper over no memory | +0.0098 ± 0.0020 | 17 / 3 | Supported |

**Finding a digit**, right out of 4,096 pairs

| Method | Far digit | Near digit | Both |
|---|---:|---:|---:|
| Learned reader, all 256 bytes | 3,961 | 3,961 | 3,961 |
| Fixed rule: longest match, all 256 | 4,096 | 4,096 | 4,096 |
| Learned reader, address shifted by 128 | 1 | 1 | 1 |
| Learned reader, latest 128 bytes | 0 | 4,096 | 0 |
| Learned reader, 128 fixed random positions | 1,942 | 2,421 | 1,142 |
| Learned reader, 128 positions chosen by learned keeper | 1,432 | 1,460 | 387 |

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Six-byte model (077) | 17,921,034 | 998,219 | 884.8 ms | 83.8 ms | 464.6 ms | 216.1 ms |
| Reader | 40,538 | 2,528 | 693.3 ms | 132.6 ms | 0.3 ms | 0.6 ms |
| Keeper | 98,540 | 6,155 | 816.5 ms | 18.0 ms | 2.5 ms | 1.4 ms |

Choosing addresses and adding boosts took a further 1.30 s on the CPU for all six methods. The reader and keeper also need 557,056 bytes of expanded lookup tables while running, plus the 256-byte history. No positions were chosen in this study. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `5b2699375d326ecc56f8c456fe53cfe3c7ec710e` |
| Tests | All 107 passed, 27 shared, 27 from 073–075, 25 from 076–078 and 28 new, none skipped |
| Smoke check | 8,371,200 integer votes identical on CPU and GPU, reference digest matched, 49 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 42,085,632 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17899800 for smoke, 17900000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 5.38 s for the full stage, 14 s in all including tests and review |
| Peak memory | 942 MiB CUDA reserved, 1,581 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- Finding an answer in made-up text is separate from improving real text. The gain on real text was small.
- All methods still hold and scan the full 256 bytes, including those that may use only 128. No memory was saved.
- The matching test, the boost formula and the 256-byte limit were supplied by people.
- All text comes from one project, and files may repeat passages. These 20 test files were used in earlier studies.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
