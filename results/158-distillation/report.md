# 158 · Distill six questions into 16 roles

**Primary verdict: fail.** Protecting the worst-affected question did slightly better than Mean-link and Ward, but by less than the required 0.001 margin, and neither lower bound was above zero. The rehearsal had warned in advance that a 0.001 gain would likely be inconclusive. Ran once at `177e590`, as [requested](../../requests/158-distillation.md). [Protocol](../../desk/158.md) · [Implementation](../../binary/DISTILL158.md) · [Rehearsal summary](rehearsal.json) · [Confirmation summary](summary.json)

## What the owner's mathematics changed

- **Exact substitution merged nothing.** All 256 student spellings had distinct teacher rows and distinct pair marginals in both stages, so the exact swap rule saved no rows. Every one of the 240 merges to reach 16 roles was a forced approximation.
- **Protecting the worst question** did change the grouping. 881 and 947 spelling pairs changed co-membership against Mean-link and Ward in confirmation. It also gave the tightest within-role certificate of the three builders. On held-out tiles it lowered worst damage by 0.00074 against Mean-link and 0.00038 against Ward, short of the 0.001 target.
- **The teacher hurt.** Students built from the actual covered tiles beat every teacher-trained student, with 95% intervals entirely in their favor. The best predictor was Protect's own grouping filled with actual counts. That makes the grouping useful and the 31-neighbor teacher the weak link.
- **Supplied, not learned.** The eight input tiles, the six pair questions and the teacher were supplied. Only the role assignments were learned. This is not an animal recognition or generation result.

## R1 · Training-only rehearsal (first)

Trained on fit folds 0–2 and scored fold 3 (2,572 originals). This was saved, synced and checked before any confirmation window was opened. It chose nothing.

| Item | Value |
|---|---|
| Changed co-memberships, Protect vs Mean-link | 1,151 supported spelling pairs |
| Changed co-memberships, Protect vs Ward | 1,625 |
| No-test controls | none |
| Simultaneous radius $r$ | 0.00115 |
| $2r$ | 0.00230 |
| Flag | **Likely inconclusive at the 0.001 margin**, since $2r \ge 0.001$ |
| Rehearsal point estimates | Damage gain +0.00018 vs Mean-link, +0.00004 vs Ward. Both are below the margin, so they would also have failed. |

## Confirmation · the locked comparison

All four fit folds (10,290 originals) were used for fitting. The 3,431 locked representatives were predicted once, with every model frozen and the hidden-pixel checks passed before scoring.

### Primary gate

Losses are multiclass Brier scores (0 to 2), averaged over the windows and questions shown. "Damage" is the worst per-question increase over the uncompressed student U.

| Control | Damage gain (Protect better if +) | Lower bound | Mean cost (Protect worse if +) | Upper bound | Verdict |
|---|---:|---:|---:|---:|---|
| Mean-link | +0.00074 | −0.00118 | −0.00042 | +0.00054 | **fail** (point below 0.001) |
| Ward | +0.00038 | −0.00153 | −0.00030 | +0.00066 | **fail** (point below 0.001) |

$r = 0.00096$ and $2r = 0.00192$ on 3,431 originals. Even a point gain of exactly 0.001 could not have passed. The mean-cost limits were met, and Protect's mean loss was slightly lower than both controls'. Held-out most-likely answers changed on 2,961 window–question pairs against Mean-link and 2,377 against Ward.

### All arms on confirmation

| Arm | Mean pair loss | Worst damage vs U | Worst question | Joint (16-way) loss |
|---|---:|---:|---|---:|
| Fixed map, actual counts | **0.70316** | −0.00840 | 4 | **0.9021** |
| Blend (Protect + Fixed) | 0.70752 | −0.00507 | 4 | 0.9051 |
| Direct Ward (actual tiles) | 0.70806 | −0.00335 | 4 | 0.9056 |
| Direct Protect (actual tiles) | 0.70923 | −0.00364 | 4 | 0.9061 |
| U, uncompressed teacher student | 0.71650 | 0 | — | 0.9116 |
| Full teacher | 0.71742 | +0.00284 | 0 | 0.9186 |
| **Protect** | 0.71873 | **+0.00261** | 3 | 0.9129 |
| Ward | 0.71903 | +0.00300 | 3 | 0.9131 |
| Mean-link | 0.71915 | +0.00335 | 3 | 0.9132 |
| Shuffled roles, same sizes | 0.74218 | +0.03688 | 1 | 0.9266 |
| Global prior | 0.74255 | +0.03524 | 1 | 0.9261 |

Questions are numbered 0 to 5 in the order (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) of covered tiles (2,2), (2,3), (3,2), (3,3).

Per-question damage against U was 0.0025, 0.0019, 0.0018, 0.0026, 0.0022 and 0.0022 for Protect. For Mean-link it was 0.0032, 0.0018, 0.0020, 0.0034, 0.0032 and 0.0023, and for Ward 0.0027, 0.0019, 0.0022, 0.0030, 0.0028 and 0.0026. Protect was flattest across questions, as intended. Single-sign losses tell the same story: Fixed did best (0.446 to 0.478) and Protect and the teacher did about the same (0.460 to 0.488).

### Separate verdicts

- **Teacher benefit: unestablished, and reversed.** Direct Protect beat Protect by 0.0095 (interval 0.0075 to 0.0115) and Direct Ward by 0.0107 (0.0087 to 0.0127). Training on the actual covered tiles was better than distilling this teacher.
- **Shuffle:** keeping the role sizes but scrambling which spellings share a role made predictions about as bad as no input at all. The learned grouping carries the signal.
- **Smaller and faster replacement: passed as defined.** Protect's model totals 1,701 bytes against the teacher's 103,247, about 61 times smaller. It is 7.6 times faster (15.7 ms vs 118.8 ms median per batch of 6,862 windows) and within the 0.002 loss limit: +0.0013, interval −0.0005 to +0.0032. However, the fixed-map and direct students are the same size class and predict better than both.

### Coverage and support

| Item | Value |
|---|---|
| Learning photos | 13,730. The thumbnail screen linked 9 pairs and excluded 9, leaving 13,721 representatives. |
| Known source links supplied | 0 |
| Split | 10,290 fit (folds of 2,573, 2,573, 2,572 and 2,572) and 3,431 confirmation |
| Supported spellings | 256 of 256 in both stages. Support 21 to 226 fit windows in confirmation, 14 to 153 in rehearsal. |
| Low-support windows (≤ 10) and fallbacks | 0 and 0, so the low-support error share is zero |
| Smallest support of any Protect witness | 21 in confirmation, 14 in rehearsal |
| Certificates | Every witness was checked against all cross-cluster pairs, and the within-role centroid bound held in all 16 roles. The pairwise-loss identity was verified on all 96 role-questions for each primary builder. |

## Run

| Item | Value |
|---|---|
| Commit | `177e5903ae10667e62c2d8da19b1dfcee78e26fc`, clean checkout. The existing private training cut was linked at the required path, unchanged. |
| Software | Python 3.12.3, g++ 13.3.0 (`-O3 -march=native`), one CPU thread, no GPU, downloads or new packages |
| Stages | Artificial checks passed. A synthetic pass (4,096 invented images) estimated the run would fit. Then grouping, rehearsal, R1 gate and confirmation. |
| Elapsed | 25 s in total. The private study took 15 s. |
| Peak memory | 209 MiB driver, 90 MiB compiler |
| Seeds | 15801 split, 15802 bank order, 15803 shuffle, 15804 bootstrap (10,000 paired resamples per stage), 15805 synthetic |

The development and final photo sets were never opened. Models, forecasts, membership, witnesses and source digests stay local.

## Reading

Holding the worst question down did what it was designed to do: the most-damaged question was damaged least. But the effect, about half to three quarters of a thousandth, is smaller than this data can resolve. A larger effect, or several times more independent photos, would be needed. The bigger finding is that the teacher, not the grouping, limited quality. The same Protect grouping filled with real outcome counts beat everything else. A next test of this rule should use a better teacher, or none.
