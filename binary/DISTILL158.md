# 158 · Distilling six questions into 16 roles

[Locked protocol and R1](../desk/158.md) · [Driver](distill158_run.py) · [Fit](distill158_roles.py) · [Scoring](distill158_score.py)

A student must give one answer for every input in the same role. Exact substitution shares a role only when the full normalized prediction agrees. When 16 roles force disagreements, Protect picks the merge whose largest pair-question disagreement is smallest. Mean-link replaces that maximum over questions with a mean. Ward minimizes the immediate weighted increase in teacher imitation loss. The same held-out covered tiles decide all three, including when a student predicts better than the teacher. This experiment supplies the input neighborhood and six questions. It cannot establish that those were discovered or that an image generator improved.

## Stage order

Use Python 3.12 and g++ on a single CPU thread. From the repository root, this command uses artificial bytes only and requires a fresh output directory.

~~~sh
python3 -B binary/distill158_run.py --mode smoke --out runs/158-development
~~~

The pinned request uses `--mode staged`. It builds both C++ kernels in the ignored output directory, runs the same unit and throughput checks, then goes through rehearsal and confirmation once. A failed check stops the process. There is no resume or confirmation-only flag.

| Step | Inputs | Held out |
|---|---|---|
| Artificial gate | Scalar and integer reference tests, then 4,096 invented 64×64 byte arrays | All real photos |
| Grouping only | The existing 13,730 raw training images, thumbnail sums in both orientations and any known source links | All predictive queries, labels and scores |
| Rehearsal | Fit folds 0–2. Two other folds supply each training answer | Fold 3 for scoring. All confirmation representatives remain outside the fit and scoring paths |
| Confirmation | Fit folds 0–3. Three other folds supply each training answer | The locked final quarter of the retained training representatives |

The learning file is the unsigned, row-major, one-byte-per-pixel `train.x` from [the existing cut](animals/faces/cut.py). The 900 development and 1,500 final images remain closed. `--source-links` accepts an existing private JSON list of known zero-based training-index pairs. Never infer links from prediction errors. Only the least index in each connected component survives. The screen reduces duplicate leakage but cannot certify unique animals.

Python 3.12 `random.Random` shuffles sorted representatives with seed 15801 and shuffles the two windows of each fit representative, initially in split order, with 15802 once. Each bank restricts that same order. The [native teacher](distill158_native.cpp) keeps the first 31 entries in each Hamming bucket. Omission is safe because later tied entries never outrank those 31. The [wrapper](distill158_data.py) keeps full queries, student addresses and hidden outcomes separate. Deployment consumes the zero-covered copy. Complementing every hidden byte must leave inputs and all predictions invariant.

In each stage, serialized predictors and all forecasts are frozen before scoring targets are extracted. Rehearsal records `R1`, including changed co-memberships over distinct **supported** spelling pairs, $r$, $2r$, and the likely power warning. The runner syncs the record, checks its contents before the next stage and verifies it again at the end. Tied partitions in either fit preclude a win against that control. No calibration or model choice uses the rehearsal.

## Fixed conventions

- The [students](distill158_roles.py) start from exact joint equality and share a single teacher cache. Integer numerators and denominators are compared by exact rational arithmetic. Each Protect witness is checked against the cross-cluster pairs. The centroid certificate is checked again per final role. The ordered pair identity is verified by histogram for all primary roles.
- The prior uses pooled empirical training counts. Direct predictions average per-spelling smoothed probabilities weighted by observed frequency. Their fallback uses that same average across all spellings. Fixed uses pooled actual counts plus one per bin, including for its global fallback. Shuffle permutes Protect role labels on increasing supported addresses with seed 15803. Blend uses the exact half-sum of Protect and Fixed. If fewer than 16 exact teacher rows remain, stop. Record the direct controls' actual role count even if it is smaller.
- [Deployment](distill158_deploy.py) stores each student's map and joint counts in its own file. The primary payload is 256 route bytes and 17 rows of 16 little-endian uint32 counts. The last row is fallback, flagged by 255 in the route. U can require two bytes per route entry. Other controls use the width of their largest stored integer. Teacher order is implicit in the ordered five-byte records. The storage decision includes the format and feature metadata. There is no extra lookup index. Code, transient buffers and interpreter overhead are excluded from serialized model size. Peak resident memory is reported separately.
- The matched CPU benchmark covers raw masked input through joint counts and all six marginal numerators with their common denominator. Each arm uses the same batch, one warm-up and seven passes in alternating order. Compare the exact median batch times. Per-window nanoseconds are rounded for display. No student calls the teacher for inference.
- Six pair scores are sums over four bins. Sign scores use both bins. Loss rounding is per window and question, once, to the nearest billionth, ties upward. The [paired bootstrap](distill158_boot.cpp) uses `mt19937_64` seeded 15804 separately at each stage with rejection before modulo. The 9,500th of 10,000 maxima defines the 20-coordinate radius. Both windows move together. Paired percentile intervals are descriptive except where specified in the protocol.
- The synthetic throughput estimate multiplies the entire timed synthetic study by 18, then adds a minute. This covers quadratic input scaling with headroom. It is an estimate. The outer command enforces wall and memory limits.

## Reading an aggregate summary

| Field | Interpretation |
|---|---|
| `R1` | Rehearsal only. Divide `r`, `two_r` and `margin` by `common_denominator`. If $2r$ reaches 0.001, a gain at the target cannot have a strictly positive lower bound at this width. |
| `diagnostics` | Exact sharing, fit-time changed decisions, certificates, co-membership changes, spelling support and the smaller endpoint support of each witness in aggregate |
| `scores.arms` | Divide each pair, sign or joint total by `windows × unit`. Divide overall `total`, damage, differences, radii and interval endpoints by `den × unit`. Question indices are zero-based in the listed pair order. |
| `scores.vs_controls` | Positive damage gain favors Protect. Positive mean cost hurts it. Changes in most likely answers count held-out window–question pairs with ties broken low. |
| `scores.primary` | Only confirmation is eligible. Point failure, inconclusive uncertainty, identical partitions and insufficient coverage are distinct outcomes. |
| `scores.teacher_benefit` and `scores.replacement` | Separate teacher-value and deployment claims. Neither rescues the primary test. |
| Low support | At most ten training windows, including zero. Divide `low_support_pair_misses` by the sum of `pair_misses`, and `low_support_total` by `total`. Report an undefined share if its denominator is zero. |

Public output is limited to screened aggregate summaries and the report. Keep all other files local, including source membership, source digests, tie order, forecasts, witnesses, models, photos, build files and raw logs.
