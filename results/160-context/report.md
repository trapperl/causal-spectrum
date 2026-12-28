# 160 · The context operator can replace the teacher for forming groups here

**Verdict: pass.** Using only eight visible signs, the owner's context operator (C) formed better groups than direct training and met the bar for replacing the 32-sign teacher. **Credit for its special weighting is unresolved:** plain overlap averaging (H) did about as well, and the data cannot separate them.

Gain is the rival's mean loss minus C's. Positive favors C.

| Comparison | Gain for C | Bound | Verdict |
|---|---:|---|---|
| Against direct training (D) | +0.00657 | lower +0.00385, needed above 0 | **pass** |
| Against the 32-sign teacher (T) | +0.00092 | lower −0.00065, needed at least −0.00200 | **pass** |
| Against plain overlap averaging (H) | +0.00043 | two-sided −0.00089 to +0.00175 | **unresolved** |

**What the owner's mathematics did.** C applies the shared-context operator $W$ once: patterns that agree on partial views lend each other evidence. That was enough to do the teacher's grouping job without the teacher. It worked as a way to *share evidence*. This does not test the exact swap rule. All 256 patterns had different profiles in every method, so the exact rule merged nothing.

**Read this with section 3.** The main gate can also pass on pure noise. The information split indicates that most of the photo gain is real, but that split was planned as descriptive.

This is an internal comparison on reused training photos, not independent confirmation. [Protocol](../../desk/160.md) · [Request](../../requests/160-context.md) · [Replay data](replay.json) · [Summary data](summary.json)

## 1. Replay of 159

All 24 totals for T, D and U matched 159 exactly on fold 3, then again on folds 0–2 and pooled.

| Comparison | Gain for C | Bound | Verdict |
|---|---:|---|---|
| Against direct training (D) | +0.00747 | lower +0.00463, needed above 0 | **pass** |
| Against the 32-sign teacher (T) | +0.00061 | lower −0.00103, needed at least −0.00200 | **pass** |
| Against plain overlap averaging (H) | +0.00085 | two-sided −0.00087 to +0.00257 | **unresolved** |

The replay warned that a 0.001 gain over D might not be resolvable (penalty 0.00283) and that all seven diagnostics had radii above 0.001. The actual gain over D was far larger than its penalty. The replay is not in the pooled result.

## 2. Main result

| Comparison | Fold 0 / 1 / 2 |
|---|---|
| D → C | +0.00569 / +0.00687 / +0.00714 |
| T → C | +0.00023 / +0.00159 / +0.00095 |
| H → C | −0.00052 / +0.00062 / +0.00118 |
| U → C | +0.00444 / +0.00351 / +0.00387 |

- C beat D and T in all three folds. H beat C in fold 0.
- The pooled penalty against T was 0.00157, so C could trail by 0.00043 and still pass. It led instead. The lower bound is below zero, so **C is close enough to the teacher, not proven better**.
- C kept 116% of the teacher's gain over D.

| Profile used to form groups | Mean loss | Joint 16-way loss | Largest question change from U |
|---|---:|---:|---:|
| **C, context operator** | 0.70777 | 0.90571 | −0.00230 |
| H, plain overlap averaging | 0.70820 | 0.90605 | −0.00245 |
| T, 32-sign teacher | 0.70870 | 0.90628 | −0.00145 |
| Z, four shuffles | 0.70873 | 0.90632 | varies |
| A, T with stratum averages | 0.70891 | 0.90640 | −0.00105 |
| Y, four shuffles | 0.70945 | 0.90676 | varies |
| U, all 256 patterns, larger budget | 0.71171 | 0.91232 | 0 |
| A8, T8 with stratum averages | 0.71354 | 0.90943 | +0.00280 |
| D, direct training | 0.71434 | 0.91000 | +0.00454 |
| R, D without pseudocounts | 0.71487 | 0.91043 | +0.00396 |
| B8, own pattern only | 0.71577 | 0.91110 | +0.00534 |
| N0, matched shrinkage | 0.71593 | 0.91078 | +0.00558 |
| T8, eight-sign teacher | 0.71623 | 0.91133 | +0.00541 |
| N, four shuffles | 0.72282 | 0.91504 | varies |

C beat U on all six questions. Negative values in the last column mean a map beat U on every question.

## 3. The main gate also passes on random data

The required warm-up on random artificial bytes, where nothing can be predicted, also passed: C beat D by +0.00539 with lower bound +0.00374. The likely cause is overfitting. D chooses its groups using the same outcomes that then fill them, so it locks in chance patterns. C averages over many windows and does so less. **So beating D does not by itself show that C found real structure.** I did not catch this when reviewing the design.

The planned split of the loss tells the two cases apart:

| Data | Path | Loss drop | From groups that keep more information | From easier-to-estimate answers |
|---|---|---:|---:|---:|
| Photos, pooled | D → C | +0.00657 | +0.00586 | +0.00071 |
| Photos, pooled | D → T | +0.00564 | +0.00491 | +0.00073 |
| Photos, pooled | C → T | −0.00092 | −0.00095 | +0.00003 |
| Random artificial data | D → C | +0.00539 | −0.00079 | +0.00618 |
| Random artificial data | D → T | +0.00481 | −0.00005 | +0.00486 |
| Random artificial data | C → T | −0.00058 | +0.00074 | −0.00132 |

- **On photos, about 89% of C's gain over D came with groups that keep more real information** about the hidden signs. It was positive in all three folds and in the replay (+0.00632, +0.00511, +0.00663, +0.00584 for folds 3, 0, 1, 2).
- On random data none of it did. The whole gain came from easier-to-estimate answers.
- The split has no planned bounds, so this is strong descriptive evidence, not a tested claim.

## 4. Seven diagnostic contrasts

| Contrast | Gain | Two-sided interval | Verdict | Folds 0 / 1 / 2 | Same contrast on random data |
|---|---:|---|---|---|---:|
| A → T, particular outcomes vs stratum averages | +0.00021 | −0.00194 to +0.00236 | unresolved | −0.00016 / −0.00039 / +0.00118 | +0.00040 |
| B8 → C, borrowing at all | +0.00799 | +0.00457 to +0.01142 | positive | +0.00767 / +0.00751 / +0.00881 | +0.00535 |
| H → C, column normalization | +0.00043 | −0.00089 to +0.00175 | unresolved | −0.00052 / +0.00062 / +0.00118 | −0.00014 |
| N0 → C, whose outcomes are borrowed | +0.00815 | +0.00452 to +0.01179 | positive | +0.00846 / +0.00680 / +0.00920 | +0.00502 |
| T8 → T, net effect of the wider teacher | +0.00754 | +0.00394 to +0.01114 | positive | +0.00659 / +0.00718 / +0.00884 | +0.00340 |
| Y → T, particular outcomes within a stratum | +0.00075 | −0.00103 to +0.00252 | unresolved | +0.00068 / +0.00031 / +0.00125 | −0.00069 |
| Z → T, real alignment of the extra 24 signs | +0.00004 | −0.00178 to +0.00185 | unresolved | +0.00041 / −0.00081 / +0.00051 | −0.00064 |

- **Supported:** borrowing helps, and it matters whose outcomes are borrowed. The wider teacher beats its eight-sign version. All three contrasts were also positive on random data, by +0.00535, +0.00502 and +0.00340, so part of each may be reduced overfitting.
- **Unresolved:** the other four. None is evidence that two methods are equal.
- **What the teacher's extra 24 signs add is unresolved.** Reassigning them between photos changed the mean loss by only 0.00004, but the interval is wide.

## 5. Where the teacher's advantage came from

| Step | Gain |
|---|---:|
| D → R | −0.00053 |
| R → B8 | −0.00090 |
| B8 → A8 | +0.00223 |
| A8 → A | +0.00464 |
| A → T | +0.00021 |
| **D → T** | **+0.00564** |

The largest step is A8 → A, which changes *which patterns* lend evidence while using their averages. Restoring the particular outcomes (A → T) added almost nothing. The order of steps affects this accounting, so it is not a unique explanation.

Share of teacher votes by the number of student signs that differ:

| Teacher | Distance 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| T | 10.9% | 31.9% | 34.4% | 17.6% | 4.6% | 0.6% |
| T8 | 93.1% | 6.9% | 0.0% | 0.0% | 0.0% | 0.0% |
| Z, four shuffles | 9.5% | 29.4% | 34.7% | 19.8% | 5.7% | 0.8% |

T8 mostly looks at its own pattern. T spreads its votes over nearby patterns, as C does by design. Z's matches on the eight signs are only slightly worse than T's.

| Shuffle | Mean loss above its reference | Range over four seeds | Folds 0 / 1 / 2 |
|---|---:|---|---|
| N vs C | +0.01505 | +0.01426 to +0.01559 | +0.01549 / +0.01368 / +0.01596 |
| Y vs T | +0.00075 | +0.00012 to +0.00121 | +0.00068 / +0.00031 / +0.00125 |
| Z vs T | +0.00004 | −0.00046 to +0.00059 | +0.00041 / −0.00081 / +0.00051 |

Y changed the outcome on 81% of donor votes. N is descriptive only, because its shuffles add noise of their own.

## 6. Support and groups

| Score fold | Min / max support | Changed pairs C vs D | C vs T | C vs H | C group sizes |
|---|---|---:|---:|---:|---|
| 0 | 17 / 170 | 3,245 | 1,614 | 970 | 11–20 |
| 1 | 15 / 176 | 3,269 | 1,615 | 342 | 11–21 |
| 2 | 14 / 179 | 2,704 | 1,294 | 585 | 12–21 |
| 3 (replay) | 14 / 153 | 3,339 | 1,605 | 984 | 10–22 |

- C changed 22,878 of 92,616 most likely pair answers against D, 12,174 against T and 7,578 against H. The most likely joint answer changed in 5,005, 3,885 and 1,655 of 15,436 windows.
- No empty contexts, fallbacks, unmatched budgets or identical maps. H and C often grouped alike.
- C and N0 had identical own-pattern weight in every bank. That weight rises with frequency, so N0 may partly group patterns by how common they are:

| Pattern's windows in the bank | 1-15 | 16-31 | 32-63 | 64-127 | 128+ |
|---|---:|---:|---:|---:|---:|
| Own-pattern weight | 2.4% | 4.2% | 7.4% | 10.3% | 14.9% |

## 7. Cost and run record

| | C alone | Teacher route |
|---|---:|---:|
| Build profiles | 191 ms | 205 ms |
| Form groups | 137 ms | 142 ms |
| Model with metadata | 1,701 bytes | 1,701 bytes |
| Prediction per window | 1.6 µs | 1.6 µs |
| Visible signs needed to train | 8 | 32 |

C is not faster to train. Its advantage is that it needs neither the outer signs nor a neighbor search. A separate C build that never saw the outer signs or any teacher output reproduced the same groups, model bytes and forecast bytes in all four rotations.

| | |
|---|---|
| Commit | `a866d11ba12ad4d881bd75e2fcfe1be05aeaa9a6` |
| Attempts | One, no retries |
| Time | 71 s in total, 54 s for the private study |
| Peak memory | 246 MiB, one CPU thread, no GPU |
| Largest tracked integer | 1,500 bits |
| Scored | 7,718 originals, 15,436 windows, 42,000 paired draws per fold |
| Versions | Python 3.12.3, g++ 13.3.0 |

Departures from the protocol: none in the run. Section 3 adds aggregate scores from the artificial warm-up, which the request treats as having no bearing on the photo question. I include them because they limit what the main gate can show. The warm-up files stay local. The old confirmation, development and final photos were not read.

## Limits

- Bounds are approximate, hold for these fitted maps and fixed shuffles, and cannot correct for reusing these photos.
- C, its half-view width and Mean-link were chosen after seeing 159.
- One task, eight visible signs and 16 groups.

## Suggested next step

Before spending independent photos, change the main gate so noise cannot pass it. Either form the groups on one set of photos and fill their counts from another, or make the kept-information measure a decision with its own bound. Carry both C and H forward.
