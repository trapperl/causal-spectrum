# 161 · The context groups keep more real information, and noise does not pass

**Verdict: pass.** Groups formed by the owner's context operator (C) kept more real information about the hidden signs than direct grouping (D), on photos neither map had seen. The same test on random data did not pass. **The operator's special weighting earns no extra credit:** C did not beat plain overlap averaging (H), which scored about the same.

| | Photos | Random data |
|---|---|---|
| **C over D, retained information (primary)** | +0.00670, interval +0.00461 to +0.00879: **pass** | +0.00050, interval −0.00042 to +0.00143: **miss** |
| **C over H, retained information** | −0.00024, interval −0.00102 to +0.00053: **miss** | −0.00006: miss |
| **C over D, prediction with fresh counts** | +0.00705: **positive** | +0.00038: miss |

Q is the chance that two different photos in the same group share an answer, averaged over the six hidden-sign pairs. A gain of 0.001 is one extra match per 1,000 same-group pairs. The target was 0.001. **C gained about 6.7.**

**What the owner's mathematics did.** C applies the shared-context operator $W$ once, so patterns that agree on partial views lend each other evidence. That changed the groups: C and D disagree on whether 3,474 of 32,640 pattern pairs belong together. Measured above a single group, C kept 24% more than D. This supports the operator as a way to share evidence. It does not test exact interchangeability: all 256 patterns had different profiles, so the exact rule again merged nothing.

This is internal evidence on reused photos, not independent confirmation. [Protocol](../../desk/161.md) · [Request](../../requests/161-structure.md) · [Random control](control.json) · [Photo data](summary.json)

## 1. This settles the doubt left by 160

In 160 the main gate also passed on random data. The control first reproduced that old random gain of +0.00539. Then 161 was run on the same random bytes, before any photo was opened. The information test missed its target there.

| Check for the primary | Required | Photos | Random data |
|---|---|---|---|
| Gain in Q | at least 0.00100 | +0.00670 | +0.00050 |
| Lower endpoint | above 0 | +0.00461 | −0.00042 |
| Both folds positive | yes | yes | yes |
| Shuffles at or above the gain | at most 49 of 7,999 | 0 | 987 |

One random control shows that this known failure is fixed. It does not measure how often noise would pass.

## 2. All four information contrasts

| Contrast | Gain in Q | Working interval | Folds 2 / 3 | Verdict |
|---|---:|---|---|---|
| **C over D, primary** | +0.00670 | +0.00461 to +0.00879 | +0.00647 / +0.00658 | pass |
| C over H | −0.00024 | −0.00102 to +0.00053 | −0.00071 / +0.00010 | miss |
| C over N0 | +0.00851 | +0.00622 to +0.01079 | +0.00817 / +0.00878 | pass |
| H over D | +0.00694 | +0.00483 to +0.00906 | +0.00717 / +0.00648 | pass |

On random data:

| Contrast | Gain in Q | Working interval | Folds 2 / 3 | Verdict |
|---|---:|---|---|---|
| **C over D, primary** | +0.00050 | −0.00042 to +0.00143 | +0.00058 / +0.00095 | miss |
| C over H | −0.00006 | −0.00073 to +0.00061 | +0.00038 / +0.00006 | miss |
| C over N0 | +0.00046 | −0.00050 to +0.00142 | +0.00077 / +0.00066 | miss |
| H over D | +0.00056 | −0.00039 to +0.00152 | +0.00020 / +0.00089 | miss |

- **C and H both clearly beat D.** C also beat N0, so it matters whose evidence is borrowed.
- **C does not beat H by the target amount.** The upper endpoint, +0.00053, is below 0.001. The two folds disagree in sign.
- Equivalence of C and H is **not** established. The lower endpoint, −0.00102, falls just outside the −0.001 limit.
- H did not beat C by the target either.

| Map | Q, photos | Above one group, photos | Q, random | Above one group, random |
|---|---:|---:|---:|---:|
| H, plain overlap averaging | 0.29222 | +0.03468 | 0.25029 | +0.00023 |
| C, context operator | 0.29197 | +0.03444 | 0.25023 | +0.00017 |
| D, direct grouping | 0.28527 | +0.02774 | 0.24973 | −0.00033 |
| N0, matched shrinkage | 0.28346 | +0.02593 | 0.24977 | −0.00029 |
| One group | 0.25753 | 0 | 0.25006 | 0 |

## 3. Prediction, with fresh and reused counts

The groups stay fixed. Only the photos that fill in the answers change. Every table uses 2,572 originals.

| Effect | Photos | Interval | Verdict | Random data | Interval | Verdict |
|---|---:|---|---|---:|---|---|
| **F**, C over D with fresh counts | +0.00705 | +0.00393 to +0.01016 | positive | +0.00038 | −0.00098 to +0.00175 | miss |
| **R**, C over D with reused counts | +0.00769 | +0.00448 to +0.01090 | positive | +0.00474 | +0.00262 to +0.00685 | positive |
| **J**, extra gain from reuse | +0.00065 | −0.00119 to +0.00248 | miss | +0.00435 | +0.00182 to +0.00688 | positive |

- **On photos, the advantage holds with fresh counts.** About 95% of the fresh gain matches the information gain.
- **On random data, the advantage appears only when labels are reused.** This is the effect that fooled the 160 gate.
- On photos the extra gain from reuse was small and missed its target. Its interval reaches +0.00248, so a moderate reuse effect is not ruled out.

| Map | Fresh, photos | Reused, photos | Fresh, random | Reused, random |
|---|---:|---:|---:|---:|
| C, context operator | 0.71006 | 0.71064 | 0.75187 | 0.75306 |
| D, direct grouping | 0.71711 | 0.71834 | 0.75226 | 0.75780 |
| H, plain overlap averaging | 0.70992 | 0.71038 | 0.75111 | 0.75307 |
| N0, matched shrinkage | 0.71847 | 0.71951 | 0.75211 | 0.75765 |

The residual checks agree exactly. On photos the D minus C gap in answer error was +0.00035 with fresh counts and +0.00099 with reused counts, and their difference equals J. That residual includes finite counts and smoothing, not only reuse.

## 4. Conditional shuffles

Each test keeps what the rival's groups already capture and asks whether the other map adds association.

| Does X add association given B's groups? | Photos: shuffles at or above | Photos: observed / median / cutoff | Random: shuffles at or above |
|---|---:|---|---:|
| C given D | 0 | +0.00670 / −0.00577 / −0.00447 | 987 |
| C given H | 9 | −0.00024 / −0.00094 / −0.00037 | 3,355 |
| C given N0 | 0 | +0.00851 / −0.00660 / −0.00519 | 498 |
| D given C | 0 | −0.00670 / −0.01002 / −0.00853 | 7,584 |
| D given H | 0 | −0.00694 / −0.00986 / −0.00838 | 7,639 |
| H given C | 0 | +0.00024 / −0.00112 / −0.00064 | 2,382 |
| H given D | 0 | +0.00694 / −0.00584 / −0.00451 | 722 |
| N0 given C | 0 | −0.00851 / −0.01193 / −0.01035 | 7,446 |

- On photos, all eight directions met the 49-shuffle limit.
- **D also adds something C misses.** The D given C test passed even though D keeps less information overall. This suggests C gained more useful distinctions than it lost, but did lose some. The protocol warned that this test alone cannot decide which map is better.
- On random data no direction passed.

| Rival B | Strata | Single-photo strata | Photos in strata where routes and answers both vary |
|---|---:|---:|---:|
| D, tested with C | 495 | 31 | 5,085 of 5,144 |
| C, tested with D | 512 | 7 | 5,092 of 5,144 |
| H, tested with C | 507 | 6 | 2,735 of 5,144 |
| N0, tested with C | 480 | 57 | 4,979 of 5,144 |

## 5. Groups and support

| Map | Patterns per group | Training windows per group | Smallest pooled half-cell | Smallest fold half-cell |
|---|---|---|---:|---:|
| C | 10–27 | 359–1,006 | 159 | 77 |
| D | 3–36 | 103–1,336 | 53 | 21 |
| H | 7–26 | 245–1,142 | 130 | 58 |
| N0 | 2–70 | 103–1,978 | 43 | 20 |

- Every map had 16 groups. There were no missing estimates, fallbacks, empty groups, empty contexts or identical maps.
- Pattern support in map building ranged from 8 to 106 windows. C and H disagreed on only 774 pattern pairs.

## 6. Run record

| | |
|---|---|
| Commit | `60b138e4bf0bfa1ea9cdf1da91e83d9b014331ce` |
| Attempts | One, no retries |
| Time | 11 s in total, 2.8 s for the photo study, 1.0 s of that for shuffles |
| Peak memory | 314 MiB, one CPU thread, no GPU |
| Largest integer | 6,027 bits |
| Data | Maps from 5,146 originals (folds 0 and 1), scored on 5,144 others (folds 2 and 3) |
| Payload | 1,344 bytes per predictor |
| Seeds | split 15801, order 15802, artificial 16005, sides 16112 and 16113, shuffles 16120–16123 |
| Versions | Python 3.12.3, g++ 13.3.0 |

Departures from the protocol: none. The old confirmation, development and final photos were not read.

## Limits

- Intervals are normal approximations for these fixed maps. They do not cover rebuilding the maps or the choice of this question after seeing 160.
- Folds 0–3 were all used in earlier studies.
- One task, eight visible signs, six pair questions and 16 groups.

## What this supports next

- **Keep C and H together.** H is simpler, and nothing here favors C's weighting over it.
- The sharing result is now strong enough to be worth a frozen test on new photos, if the owner wants to spend them.
- The exact swap rule is still untested on data where it has something to merge.
