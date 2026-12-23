# 071 · Predict the next letter from the last eight

**Yes. Every planned check passed.** On ten documents it had never seen, the learner guessed the next letter right 65.05% of the time, from 27 choices. Its loss was 1.691 bits per character, against 2.688 for the best simple method.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Does it predict the next letter well?** | Average loss below 3 bits per character | 1.691 | Met |
| **Is it better than simpler methods?** | Loss reduction against separate letters | +2.173 ± 0.018 bits | Supported |
|  | Loss reduction against shuffled | +3.310 ± 0.019 bits | Supported |
|  | Loss reduction against letter frequency | +2.428 ± 0.019 bits | Supported |
|  | Loss reduction against last two letters | +0.999 ± 0.017 bits | Supported |

Loss measures how surprised the model was by the real next character. Lower is better. Reductions are averaged over ten documents, ± one standard error. Supported means better by more than two standard errors.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/071-characters.md) · [Design](../../binary/SHARED.md)

## What to notice

- **Joining letters is what works.** Using the same eight letters one at a time gave 3.862 bits, close to using letter frequency alone.
- **It was better on all ten documents** against every other method. The results held when related documents were counted as pairs.
- **It is not only repeating what it has seen.** On the 21,931 places where the exact eight letters never came up in training, loss was 1.741 bits.
- **The tables are large.** They take 60.0 MB, about 108 bytes for every training character. This is not a compressed model.
- **Shuffled did worse than letter frequency.** Long contexts learned from mixed-up answers are confidently wrong.

## The test

The learner is a set of lookup tables. Each table looks at a fixed group of inputs, and stores whole-number votes for each answer based on how often that answer followed in training. Votes from all tables are added up and the highest total wins. The same code is used for digits in 070, text in 071 and sand in 072, but each task learns its own tables. People chose which inputs go together.

Here the input is the last eight characters, and the answer is the next one. Text is reduced to lowercase letters and single spaces. It trained on 71 of this project's own documents, 556,521 examples, and was tested on ten others, 74,336 characters. At every step it was given the real previous letters, not its own guesses.

| Method | What it uses |
|---|---|
| Joined letters | Eight tables, for the last one, two, three and up to eight letters together |
| Separate letters | Eight tables, one for each position on its own |
| Last two letters | A standard count of what follows each pair |
| Letter frequency | How common each letter is |
| Shuffled | Same tables as joined letters, learned from mixed-up answers |

## Scores

Lower loss is better.

| | Loss, bits per character | Right first guess | Loss on new contexts | Right first guess on new contexts |
|---|---:|---:|---:|---:|
| Joined letters | 1.691 | 65.05% | 1.741 | 62.25% |
| Last two letters | 2.688 | 39.31% | 2.834 | 34.39% |
| Separate letters | 3.862 | 18.27% | 3.936 | 14.90% |
| Letter frequency | 4.116 | 16.37% | 4.160 | 13.20% |
| Shuffled | 5.002 | 12.10% | 4.815 | 10.29% |

**Loss by document, bits per character**

| Document | Characters | Joined letters | Last two letters | Separate letters | Letter frequency | Shuffled |
|---|---:|---:|---:|---:|---:|---:|
| DIRECT.md | 7,908 | 1.582 | 2.653 | 3.857 | 4.126 | 4.990 |
| DIRECT-RESULTS.md | 3,921 | 1.643 | 2.606 | 3.857 | 4.121 | 4.995 |
| TRAVEL.md | 9,529 | 1.680 | 2.697 | 3.866 | 4.119 | 5.042 |
| TRAVEL-RESULTS.md | 3,665 | 1.643 | 2.731 | 3.857 | 4.113 | 4.953 |
| ROLLOUT.md | 11,765 | 1.681 | 2.701 | 3.864 | 4.117 | 4.999 |
| ROLLOUT-RESULTS.md | 4,039 | 1.705 | 2.719 | 3.864 | 4.112 | 4.995 |
| RULES.md | 10,334 | 1.687 | 2.686 | 3.868 | 4.119 | 5.014 |
| RULES-RESULTS.md | 6,134 | 1.747 | 2.671 | 3.846 | 4.100 | 4.940 |
| HORIZON.md | 11,255 | 1.749 | 2.697 | 3.858 | 4.105 | 4.995 |
| HORIZON-RESULTS.md | 5,786 | 1.763 | 2.707 | 3.873 | 4.126 | 5.058 |

**Loss reductions when each pair of related documents counts once.** This leaves five units instead of ten.

| Against | Ten documents | Five pairs |
|---|---:|---:|
| Last two letters | +0.999 ± 0.017 | +0.999 ± 0.020 |
| Separate letters | +2.173 ± 0.018 | +2.173 ± 0.023 |
| Letter frequency | +2.428 ± 0.019 | +2.428 ± 0.026 |
| Shuffled | +3.310 ± 0.019 | +3.310 ± 0.022 |

**Free writing.** Started with “a bright”, it wrote on its own for 96 characters:

> on log blors the normalization seeds and unrestricted and all samples only block those model se

This is one sample and was not scored. It contains no run of 32 characters copied from training.

## Size and speed

| | Stored tables, bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Joined letters | 60,032,224 | 517,516 | 392.0 ms | 10.3 ms | 71.4 ms | 137.5 ms |
| Separate letters | 25,368 | 216 | 235.9 ms | 14.5 ms | 30.1 ms | 6.5 ms |
| Shuffled | 60,032,224 | 517,516 | 454.6 ms | 19.6 ms | 60.6 ms | 7.7 ms |

Each time was measured once, so treat it as approximate. The joined-letter prediction times include the free writing, one letter at a time, which slows the GPU. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `a9b531222386200ef1ef38e1552000eaaa9e6a4b` |
| Tests | All 27 passed, none skipped, including CUDA |
| Smoke check | 1,468,179 integer votes identical on CPU and GPU, reference digest matched, 38 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 6,023,808 integer votes in the full run |
| Review | Recomputed the main comparisons and decisions from the saved counts. It did not repeat the training |
| Seeds | 16999800 for smoke, 17000000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 1.90 s for the full stage, 10 s in all including tests and review |
| Peak memory | 448 MiB CUDA reserved, 1,269 MiB host |
| GPU sharing | This runner does not take the project's GPU lock itself. No other project job was running |

## Limits

- **The test documents are close relatives of the training ones.** They come from the same project and share words and formatting. 70.50% of eight-letter contexts and 1.32% of 32-letter contexts had appeared in training. This says little about other kinds of writing.
- It predicts letters. It was not tested on meaning, and it has no digits, punctuation or capitals.
- It trained once, so the errors shown do not cover a different training set.
- The simple methods are weak references. No neural network or modern text model was compared.
- The 3-bit limit was chosen for this study.
- No correction was made for multiple comparisons.
