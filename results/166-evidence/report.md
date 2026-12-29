# 166 · Recognizing missing evidence over the frozen 165 reader: result

**Verdicts.** Strict: **no**. Budgeted: **no**. Did the decision value help: **no**. Forecasting uncertainty: **yes** against the constant. The run completed once, cleanly, in 61 s at `8e2db622739f16cf3a1fe9fa57f7b304cf308f05`. The 165 reader was replayed byte for byte on all 11,873 development answers and left unchanged.

- **Strict** never fired on either tape, as predicted beforehand. Zero changes means no overall F1 gain.
- **Budgeted decision value** stayed within the retention limits but changed very little. Fresh: +0.11 overall F1 (−0.03 to +0.27), +0.61 unsupported EM (+0.11 to +1.31). Development: +0.26 F1 (+0.13 to +0.40), +0.69 unsupported EM. The bar was +5 unsupported and +1 F1 on both tapes.
- **Advantage over matched impurity: no.** Budgeted impurity found no safe positive prefix and made no changes. Decision minus impurity on fresh was +0.11 (−0.03 to +0.27), with the upper endpoint below +0.50. Three safe simpler rivals matched or beat it on fresh: the forest, decision value without the edited views, and the old cutoff.
- **The ordinary integer forest did best**, at a cost. Budgeted forest: fresh +0.57 F1 (+0.09 to +1.14) and +4.63 unsupported EM (+3.38 to +6.05). Development +1.95 F1 (+1.55 to +2.40) and +4.39 unsupported EM. It retained 99.0% and 99.3% of exact answers and lost 0.56 and 0.49 answerable F1. Its verdict is **inconclusive**: it misses the +5.00 unsupported target on both tapes, but the fresh upper endpoint is above it.

## Budgeted arms against unchanged 165 (points; fresh 95% article interval in parentheses)

| Arm | Fresh F1 | Fresh unsupported EM | Fresh answerable F1 | Dev F1 | Dev unsupported EM | Dev answerable F1 |
|---|---|---|---|---|---|---|
| decision value (primary) | +0.11 (−0.03, +0.27) | +0.61 | −0.03 | +0.26 | +0.69 | −0.17 |
| matched impurity | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| decision, single cuts only | −0.04 | +1.34 | −0.42 | +1.45 | +3.53 | −0.63 |
| decision, no edited views | +0.25 | +1.71 | −0.15 | +0.81 | +1.87 | −0.26 |
| old gate cutoff | +0.12 | +0.97 | −0.12 | +0.20 | +0.50 | −0.10 |
| integer forest, 24 trees | +0.57 (+0.09, +1.14) | +4.63 | −0.56 | +1.95 | +4.39 | −0.49 |

Baselines: fresh F1 27.84, unsupported EM 3.53, answerable F1 34.56. Development 19.28, 2.83 and 35.78. Every budgeted arm respected both retention limits on both tapes. On fresh the primary's 15 new refusals hit 5 unsupported questions, 9 zero-overlap answers and 1 exact answer. On development its 79 hit 41 unsupported, 25 zero-overlap, 5 partial and 8 exact.

## Why so little changed

- **The tests barely see missing evidence.** On the counting set the discovered cells explain 3,494 of 135,093 units of unsupported variance (2.6%), with 131,599 left inside cells. For lost exact credit the figures are 22,758 of 161,933 (14%). The largest conflicting cell (n = 394 on fresh, 61 counting articles) mixes 56 unsupported guesses with 178 exact answers on the counting set, so no policy can refuse it without losing answers. A new distinction is needed. More data of the same kind will not resolve it.
- **The pool is answer-rich.** Removing every passage 165 touched left 19,711 questions, but only 16 to 22% are unsupported per fold (fresh 821 of 3,787), against 50% on development. That limits the gain available during fitting and calibration.
- **Teacher cross-tab** over the 32,768 training questions. Human-answerable: 19,823 quotes, 422 blanks, 1,362 failures. Human-unsupported: 4,366 quotes, 6,321 blanks, 474 failures. In the old gate subset before exclusions, unsupported rows were 874 quotes, 1,242 blanks and 116 failures. The old gate learned "did Qwen quote", which disagrees with the human label on 4,366 unsupported questions.

## Uncertainty forecasts (old emissions, Brier, millionths)

- Decision-value forecasts beat the counting-set constants on both components. Mean reduction on fresh was 6,940 (4,836 to 8,996), and on development 3,953 (2,941 to 4,951). No component was worse.
- The forest's forecasts were better on fresh: decision minus forest was −4,191 (−6,883 to −1,371). On development decision value was slightly better, +1,069 (−373 to +2,442).

## Pool and support

| Fold | Articles | Passages | Questions | Answerable | Unsupported | Old exact (K) |
|---|---:|---:|---:|---:|---:|---:|
| discover | 141 | 1,555 | 7,791 | 6,601 | 1,190 | 1,528 |
| count | 70 | 763 | 4,161 | 3,481 | 680 | 828 |
| calibrate | 70 | 771 | 3,972 | 3,310 | 662 | 673 |
| fresh audit | 70 | 710 | 3,787 | 2,966 | 821 | 701 |
| development | 35 | 1,204 | 11,873 | 5,928 | 5,945 | 1,472 |

All folds met the support floors. There were no sentinel collisions and no empty spans. Decision-value tree: 81 discovered cells, 61 supported, 56 with positive scores, and 217 counting rows marked `NO_SUPPORT`. The calibrated cutoffs for decision value were 2,500,000 (strict and budgeted alike).

## Run

- Python 3.12.3, g++ 13.3.0, CPU only, no GPU or teacher. Elapsed 60.9 s, with a forecast of 430 s and a limit of 1,800 s. Peak memory 873 MiB. New files 71 MB, kept local.
- Seeds: titles and bootstrap 166, forest 165. 2,000 paired article draws, and every interval valid on all 2,000.
- Lock `9dffd83d…af3d22`. Predictions: decision `b0ed0d8c…bba65a`, forest `062ac9cf…c04c1`, 165 `9d950f80…a60015`. The 165 inputs were verified against their recorded digests (manifest `a9442334…5ccae3d`).
- [metrics.json](metrics.json) holds the aggregates only. No IDs, labels, predictions, traces or tables are in Git.

**Next, per the protocol:** leave 165 untouched. The collision diagnosis points to a missing distinction between "the passage lacks the fact" and "the reader picked a wrong span". The current trace fields cannot separate the largest conflicting cells.
