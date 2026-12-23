# 076–078 · Scaling the integer world model

[Previous design](LAGS.md) · [Runner](scale_run.py) · [CPU checks](scale-results/cpu.json) · [Compute protocol](../COMPUTE.md)

What happens when the same learner sees more examples or has more futures to choose from? We vary a different resource in each experiment. The main language study separates the cost of storing the model from the benefit of additional data.

| Study | Resource increased | What stays fixed |
|---|---|---|
| [076 · Vision](scale_digits.py) | 60,000 → 300,000 training views | Learned pixel groups, test images |
| [077 · Text](scale_text.py) | 222,937 → 3,567,005 training targets | Last six byte positions, 20 evaluation documents |
| [078 · Planning](scale_sand.py) | 2 → 16 candidate plans per board | One fitted predictor, goals and horizon |

All use the [integer rule](shared_tables.py) from 070–075. A key identifies a tuple of inputs. Matching tables supply whole-number votes based on training counts. Longer contexts get more weight. The highest total wins, with ties going to the lowest byte. There are no attention layers, gradient updates or dense matrix products in this predictor. People still provide the record structure, representation and evaluation task. The three models are fitted separately.

### What would attention change?

In [074](../results/074-byte-text/report.md), position selection recovered the six most recent bytes from 256 candidates. At inference the selected positions stay fixed. Two inputs ending in the same six bytes get identical votes, even if earlier text would change the answer. Transformer attention computes weights for earlier positions from each query and the available keys ([Vaswani et al., section 3.2](https://arxiv.org/abs/1706.03762)). Success with our rule demonstrates a way to solve these bounded prediction problems without that mechanism. The experiments leave open how to retrieve information at a varying distance and how well attention would do at the same resource budget.

## 077 · Test compression and learning separately

### Can we store the same votes in a tenth of the space?

074 took 149,988,917 bytes for a dense array over 119 observed target bytes per key, including metadata. The [sparse implementation](scale_sparse.py) packs each context and a single next byte in a 64-bit key. It stores only nonzero votes. Support is computed before removing zeros. The unweighted vote is `floor(65536 × count / (support + 2))`, which fits in 16 bits. Subtract 32,768 for signed storage, restore it before weighting, and add the identical prior. Two binary searches find each matching run. This trades memory for additional indexing work.

The compact layout contains a 16-byte header, a 256-element int64 prior, six 8-byte headers, six uint16 positions, and ten bytes per stored entry. Report this byte count separately from peak working memory and runtime.

**Training-only preflight.** Rebuilding the original 610,190 positions gave 532,351 stored entries and 5,325,634 bytes, a 28.16× reduction. The dense model digest reproduced 074. Every 61st training input gave identical scores for all 256 possible outcomes. These are development checks. The full stage must reproduce the 074 model and prediction digests, the original 51,307 correct out of 82,366 and the compact size. Require exact dense and sparse score equality for all 256 outputs on every old and added test position, as well as CPU and CUDA agreement. A mismatch stops the run. The compression goal requires at least a tenfold reduction for this original fit.

### Does more training improve next-byte prediction?

Use the [original split](shared_text.json) of 71 training and ten test documents. Add 233 Markdown documents from the same repository, pinned by length and Git blob ID in the [manifest](scale_corpus.json). Hold out five files in each of two groups, inside and outside the sudoku subdirectory. Within each group take the five lowest SHA-256 values of `077:` followed by the relative path among files of 7,000 to 10,000 bytes. Reject identical documents. This gives 294 training files and 20 test files, with 82,366 original and 81,487 additional evaluation positions. Files in a series can share phrasing and passages. Findings apply to this project corpus.

Use raw bytes, the true preceding history and no context crossing a file boundary. Exclude the first 256 bytes of each file just as in 074. Freeze 074's six positions to isolate the data effect. Fit six prefix tables from scratch at every size. Shuffle the training row indices once with stream 7701. Take nested prefixes of that permutation without replacement. A row represents one eligible prediction, so overlapping histories can share bytes. The 074 replication is a separate comparison with a different document mix.

| Key | Share | Training targets |
|---|---:|---:|
| p06 | 1/16 | 222,937 |
| p12 | 1/8 | 445,875 |
| p25 | 1/4 | 891,751 |
| p50 | 1/2 | 1,783,502 |
| p100 | All | 3,567,005 |

**Scaling goal.** Require a reduction in bits per byte greater than two paired standard errors for the largest versus smallest fit across 20 equally weighted documents. Report both goals separately. Passing 077 requires both. Show all five sizes, every adjacent loss change, the largest versus 074 on each document group, prediction accuracy, storage and fit and prediction times. Report any flattening or reversals. Evaluate a common subset whose six-byte context never occurred even in the largest fit.

**Context ambiguity.** Count how many six-byte histories have multiple possible next bytes. Summing the most common target count for each exact history gives an upper bound on deterministic guesses using only those six bytes on those particular training rows. On 074 training data, 30,577 of 154,580 histories have multiple continuations. Even choosing the most frequent answer for each history gets only 466,727 of 610,190 right (76.49%). This is an in-sample diagnostic. It imposes no numerical ceiling on another dataset. Repeat at the largest scale.

## 076 · Generalize to unseen shifts

[073](../results/073-byte-digits/report.md) reached 91.98% on clean MNIST and 87.78% after a one-pixel right shift. Recreate the same 128 groups of 14 binary pixels from the original training images using layout seed 17300000. Require the exact 073 model, clean prediction and right-shift prediction digests.

Fit the original, five identical copies of the original, and five views per example (original plus one pixel up, down, left and right). The repetition control isolates the effect of more counts on vote smoothing. Zero-fill exposed cells. Hold out all four diagonal combinations during training. Freeze all predictions for the nine test views before decoding the official labels.

Require a supported gain in mean diagonal accuracy over 073 and a lower bound on clean gain above −2 percentage points. Average related views within each source image before computing uncertainty across 10,000 images. Also report accuracy by view, the fraction right in all nine views and gains against the repeated control. This tests generalization after supplied augmentation. The model receives no shift correction at inference.

## 078 · Choose a future for a goal

[075](../results/075-byte-sand/report.md) followed given commands. Here one predictor trains on both one-step outcomes of 256 boards at 64 × 64. Select ten positions among 257 from 4,096 matched address pairs as in 075. Streams 75001, 75005 and 78001 draw training boards, pairs and 64 new boards.

On every new board try all 16 four-command sequences, holding each command for six steps. Across 24 steps that is 100,663,296 predicted cell values. Feed back forecasts only. Count grains in the final frame inside one of two mirrored 12 × 24 regions. Use rows [31, 55) and columns [9, 21) or [43, 55), zero-based. Select the first highest predicted count for each goal. The [menu order](scale_sand.py) is fixed. Lock the forecasts and choices before simulating the test outcomes. Score every method by the real final count.

- Require supported gains against the uniform mean across all plans, always pushing toward the target, and choosing after swapping the predictions of every plan with its opposite.
- Require at least 60% of the available improvement from the uniform mean to the per-board best possible choice. An empty range fails.
- Require evidence that the selected plans fit their own boards. Shuffle the two goal choices together across boards 9,999 times (78002), preserving the plan frequencies. Require positive gain over the exact shuffle expectation and one-sided permutation p ≤ 0.01. Count ties and use the plus-one correction.

Average both goals within each board. Report actual grains for nested 2, 4, 8 and 16 plan menus, prediction errors, oracle hits and regret. Compare to the best fixed sequence per goal chosen in hindsight over all test boards. This retrospective diagnostic can reveal a strong simple strategy even when the primary checks pass. In a small development pilot it nearly tied the planner. The goal regions, menu and scoring function are provided. This tests selection among supplied plans without mid-course observations.

## Review and resource accounting

All tests use one fit per condition. Gains are oriented so positive favors the experimental method. Use the sample standard deviation of paired differences divided by the square root of the unit count. Over two standard errors is supported, below minus two is adverse, otherwise inconclusive. The lower bound subtracts two standard errors. Report unrounded decisions with no multiple-comparison correction. The board permutation check has its own threshold.

Development smoke and pilot use synthetic digits, only original training documents, and fresh generated boards. Scored stages require an RTX 4090. Each fit and every active vote must agree between CPU and CUDA. The selector runs once on CPU. The runner reports separate selection, fitting and voting times, and records the full evaluation duration including checks. An available board energy counter covers the entire task. No neural speed or energy comparison is implied.

Use a new output directory for each development run. Scoring follows the pinned requests published after this code.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for suite in shared lag scale
do
  .venv/bin/python -m unittest discover -s binary -p "test_${suite}*.py" || exit 1
done
.venv/bin/python binary/scale_run.py --study 077 --stage smoke --device cpu --out runs/scale-text-check
~~~
