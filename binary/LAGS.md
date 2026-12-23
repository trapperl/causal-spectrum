# 073–075 · Can a byte predictor discover where to look?

[Position selection](lag_core.py) · [Integer tables](shared_tables.py) · [Runner](lag_run.py) · [Audit](lag_audit.py) · [CPU references](lag-results/cpu.json) · [Previous design](SHARED.md)

In 070–072 a person chose the pixel groups, the recent characters and the nine neighboring cells. Here the learner gets more candidate positions than it can use. It must decide which ones help predict one target byte. We compare its choices with random positions and with a hand-built layout on the same examples.

| Study | What the harness supplies | What the learner chooses | Target byte |
|---|---|---|---|
| [073 · Digits](lag_digits.py) | A binary raster in shuffled pools | 14 of 49 pixels per table | Digit after the image |
| [074 · Text](lag_text.py) | 256 previous bytes in the same file | Six positions in order | Next raw byte |
| [075 · Sand](lag_sand.py) | 256 bytes around the same address in the previous frame and a command | Ten positions in order | New value of that cell |

Only text is unrestricted next-byte prediction in a document. The digit task is supervised classification. The sand task predicts all bytes of the next frame in parallel. The harness supplies record boundaries, target alignment, candidate windows and table widths. Each task fits its own tables. Reusing one algorithm leaves open how to learn these boundaries or transfer knowledge between tasks.

## What the model does

1. **Choose positions from training examples.** Start with an empty list. Temporarily append each remaining candidate and group rows with identical byte tuples. Let s count rows in one group and c count rows for each target value there. The group's score is `floor(65536 × sum(c × (c − 1)) / (s + 1))`. Sum over groups and keep the position with the largest score. Resolve ties by a seeded permutation, stream 9187. Repeat to the required width. Each row can earn support from other rows with the same target. A singleton earns none. This greedy search can miss interactions that are uninformative individually.
2. **Fit on every training row.** Selection uses at most 8,192 rows per search, sampled without replacement with the selector seed. Sand samples matched pairs. Fit the unchanged [070–072 rule](SHARED.md#shared-architecture) on all rows. For a matching key of width w, add `floor(65536 × c / (s + 2)) × 2^min(w − 1, 10)` to the target's score. The initial score is one plus the scaled, rounded-down training frequency.
3. **Predict a byte.** Pick the largest integer score, breaking ties toward the smaller byte. Unobserved target values score exactly one. Storing only observed targets in byte order preserves all 256 scores and the winner. For text and digits the evaluator expands the scores and measures the negative base-two log of the true byte's share. Sand needs only the winner.

Selection runs once on CPU. Table fitting and voting run independently on CPU and CUDA with the same selected positions. They use integer counts, sorted keys, lookups and additions. There are no neural layers, dense matrix products or backpropagation. Floating point is used for evaluation and resource accounting. Memory traffic and search cost matter. This design cannot establish an efficiency advantage over a neural model.

## Decisions fixed before scoring

A gain is learned minus control for accuracy or change score, and control minus learned for loss. Compute paired differences on the units below. One standard error (SE) is the sample standard deviation divided by the square root of the unit count. A gain above two SE is supported, below minus two SE is adverse and otherwise inconclusive. Use unrounded values and report adverse comparisons, including against the hand layout. These are descriptive single-fit comparisons without multiple-testing correction. Each study stands on its own and requires every stated condition. Diagnostics never change its decision.

### 073 · Learn pixel groups

Use the original 60,000 training images and 10,000 test images from [070](../results/070-mnist/report.md). Threshold each pixel at 128 inclusive. On each of eight passes, permute all 784 positions into 16 pools of 49 (stream 7301). Select 14 positions per pool, with selector seeds equal to the study seed plus 1 through 128. Compare those 128 tables to 128 random tables with the same pools and widths (7302). The separate hand reference uses all 145 groups from 070 with its original seed 16900000. Its clean prediction digest must reproduce 070 exactly.

Freeze predictions and rankings on the original images and predictions on a one-pixel right shift with zero padding before decoding test labels. The primary comparison uses all original images, paired by image. Require at least 90% accuracy, a supported gain over random, and a lower bound (gain minus two SE) above −3 percentage points against 070. This last test allows a small loss when removing hand-designed groups. It does not establish superiority.

Report shifted accuracy, loss on the original images and error rates when retaining 100%, 99% and 90% of the highest vote margins. Rank by winner minus runner-up, then lower test index. These margins are uncalibrated. Keep the 20 largest-margin disagreements for inspection.

**Label review.** Tables 1 and 2 of [Northcutt, Athalye and Mueller (2021)](https://arxiv.org/abs/2103.14749) report 15 concerns among 100 reviewed candidates from the 10,000 test images. Ten had a proposed correction, three fit neither option and two lacked agreement. In a separate review after scoring, intersect the official error masks for all three methods with the [published review indices](https://github.com/cleanlab/label-errors/blob/6d5d6b31a13216290afc40e5c6319399c4d15c06/mturk/mnist_mturk.json) where fewer than three of five raters supported the given digit. Keep the official labels, denominator and decision unchanged. Overlap alone cannot tell us which prediction is right. These 15 cases establish no ceiling on agreement with the answer key.

### 074 · Predict raw document bytes

Keep the [071 split](shared_text.json) of 71 training and ten held-out Markdown files. Preserve case, punctuation, spacing, digits and every UTF-8 byte. Start each file with 256 bytes of context. Never cross file boundaries. There are 610,190 training targets and 82,366 scored targets. Finish selecting lags before opening any evaluation file. Fit one table for each prefix of the six selected lags. Compare to the six most recent positions in order, a random contiguous set of six older lags starting at 2 through 251 (74001), and a trigram with one added count for each possible output.

Use the true preceding bytes for each scored prediction. Require supported reductions in bits per byte over random and trigram and a lower gain bound above −0.10 bits per byte against the recent-six reference. Weight the ten document differences equally. If selection recovers the recent-six layout exactly, report that equivalence. Also report pooled accuracy and loss, sensitivity over five document families and scores where the learned six-byte key never occurred in training.

Generate 96 bytes separately from a fixed prompt using integer sampling (74002). Record the digest, ASCII count and UTF-8 validity only. This sample carries no score. The reused documents measure prediction within this project. The alphabet and histories differ from 071, so the two losses are on different scales.

### 075 · Forecast the consequences of commands

Use one model for both drift directions. Show it 128 training boards at 64 × 64, each with both one-step outcomes, for 1,048,576 training rows. Select from 4,096 matched address pairs (75005). Candidate k reads the previous frame at the target address plus k − 128, wrapping around the flattened frame. Candidates 0 through 255 contain raster bytes. Candidate 256 contains the command. The selector receives no row stride, neighbor list or motion code.

Use every prefix of the ten choices. Compare to a hand layout with the center, eight neighbors and command, a permutation of the raster positions retaining the command at its selected rank, the learned layout with the command removed, and persistence. Streams 75001–75004 draw training boards, test boards, commands and the random layout.

Start each of 32 new boards under two opposite plans. Each consecutive pair of commands contains both directions in random order in one plan and reversed order in the other. Feed only the previous forecast and the next command for 32 steps, including the rim. There are 8,388,608 predicted bytes per method. Freeze every forecast before the reference simulator produces any test futures. No intermediate truth, physics correction or mass repair enters prediction.

Pair the two plans within each starting board. Score changes by dividing correct changes from the initial frame by the union of predicted and true changes, across both paths and all steps. Separately score accuracy on both branches at positions where the true branches disagree. Average each measure across starting boards.

- Require a mean change score of at least 0.60 and supported gains over both persistence and random positions.
- Require selection of the command, at least 0.75 accuracy where the plans diverge and a supported gain there over the command-blind model.

Report recovered neighbors, exact paths, mass drift, total accuracy, all controls and snapshots for board zero. A pass would show controlled prediction in this specific simulator. The harness still provides a frame clock, an address and commands. Planning and choosing actions remain separate questions.

## Reproduction

Run from the project root with the [existing environment](../COMPUTE.md). Use fresh directories. For example, this development check uses only the digit fixture, training documents and generated worlds.

~~~sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m unittest discover -s binary -p 'test_shared*.py'
.venv/bin/python -m unittest discover -s binary -p 'test_lag*.py'
for study in 073 074 075
do
  .venv/bin/python binary/lag_run.py --study "$study" --device cpu --stage smoke --out "runs/check-$study" || exit 1
done
~~~

Smoke and pilot are development only. Use the separately pinned requests for scored runs. The smoke reference checks integer outcomes, layout and selection. The full run requires agreement on the fitted model digest and every active integer vote across devices. The separate review checks record linkage and reconstructs decisions from saved counts or paired scores with absolute tolerance 1e-12 on derived statistics.

Report selector time separately from fit and voting, table storage including position and target maps, peak resources and whole-run duration. Device prediction timings include the backend's transfers and exclude creating input windows. A board energy counter, when available, covers the whole task including CPU cross-check time and display activity.
