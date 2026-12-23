# 074 · Find which earlier bytes predict the next one

**Yes. Every planned check passed.** Offered 256 earlier bytes, the learner picked the last six, nearest first. That is exactly the choice a person made, so the two models are identical. It guessed the next byte right 62.29% of the time, with a loss of 1.971 bits.

| Question | Evidence fixed before the run | Result | Outcome |
|---|---|---:|---|
| **Did it choose useful positions?** | Loss reduction against six older bytes | +3.421 ± 0.021 bits | Supported |
|  | Loss reduction against last two bytes | +1.245 ± 0.027 bits | Supported |
| **Can it match the hand choice?** | Lower bound above −0.10 bits | 0.000, identical | Met |

Loss measures how surprised the model was by the real next byte. Reductions are averaged over ten documents, ± one standard error. Supported means better by more than two standard errors, and adverse means worse by more than two.

[Summary](summary.json) · [Smoke](smoke.json) · [Review](review.json) · [Request](../../requests/074-byte-text.md) · [Design](../../binary/LAGS.md)

## What to notice

- **It found the obvious answer without being told.** Nearby bytes are the most useful for text. This confirms the search works, but it did not find anything better than the hand choice.
- **The check against the hand choice adds nothing more.** The models are the same, so the difference is exactly zero.
- **Position matters a lot.** Six bytes from further back, 25 to 30 places earlier, gave a loss of 5.384 bits.
- **It was better on all ten documents** than both of the other methods.
- **New contexts are harder.** Where the exact six bytes had never come up, loss was 2.670 bits.
- **The tables are large**, at 150 MB for 0.61 million training bytes.

## The test

The learner is a set of lookup tables. Each table looks at some inputs together and stores whole-number votes for each answer, based on how often that answer followed in training. Votes are added up and the highest total wins.

In 070–072 people chose which inputs to look at. **Here the learner chooses.** It starts with nothing and adds one input at a time, each time taking the one that best sorts the training examples by their answer. Each search looks at no more than 8,192 training examples. The tables are then built from all of them.

The text is this project's own documents, kept as raw bytes with capitals, digits and punctuation. It trained on 71 documents, 610,190 examples, and was tested on ten others, 82,366 bytes. Positions were chosen before any test document was opened. At every step it was given the real previous bytes.

| Method | What it uses |
|---|---|
| Learned positions | Six of the last 256 bytes, chosen by the learner |
| Last six bytes | The hand choice |
| Six older bytes | Six neighboring bytes from further back, picked at random |
| Last two bytes | A standard count of what follows each pair |

## Scores

Lower loss is better.

| | Loss, bits per byte | Right first guess | Loss on new contexts | Right first guess on new contexts |
|---|---:|---:|---:|---:|
| Learned positions | 1.971 | 62.29% | 2.670 | 50.80% |
| Last six bytes | 1.971 | 62.29% | 2.670 | 50.80% |
| Last two bytes | 3.230 | 39.01% | 3.931 | 34.07% |
| Six older bytes | 5.384 | 11.99% | 5.989 | 9.99% |

New contexts are the 16,993 places where the exact six bytes never came up in training.

**Loss by document, bits per byte**

| Document | Bytes scored | Learned positions | Last six bytes | Last two bytes | Six older bytes |
|---|---:|---:|---:|---:|---:|
| DIRECT.md | 8,466 | 1.777 | 1.777 | 3.149 | 5.290 |
| DIRECT-RESULTS.md | 4,440 | 1.957 | 1.957 | 3.103 | 5.403 |
| TRAVEL.md | 10,297 | 1.908 | 1.908 | 3.244 | 5.347 |
| TRAVEL-RESULTS.md | 4,122 | 1.944 | 1.944 | 3.219 | 5.422 |
| ROLLOUT.md | 12,822 | 1.923 | 1.923 | 3.240 | 5.346 |
| ROLLOUT-RESULTS.md | 4,583 | 2.065 | 2.065 | 3.256 | 5.530 |
| RULES.md | 11,227 | 1.986 | 1.986 | 3.284 | 5.380 |
| RULES-RESULTS.md | 6,964 | 2.029 | 2.029 | 3.193 | 5.448 |
| HORIZON.md | 12,472 | 1.984 | 1.984 | 3.187 | 5.332 |
| HORIZON-RESULTS.md | 6,973 | 2.245 | 2.245 | 3.389 | 5.525 |

**Loss reductions when each pair of related documents counts once**

| Against | Ten documents | Five pairs |
|---|---:|---:|
| Six older bytes | +3.421 ± 0.021 | +3.421 ± 0.029 |
| Last two bytes | +1.245 ± 0.027 | +1.245 ± 0.021 |

**Free writing.** It also wrote 96 bytes on its own. All 96 were plain ASCII and the result was valid UTF-8. This was not scored, and the text itself was not kept.

## Size and speed

| | Stored bytes | Table rows | Learning, CPU | Learning, GPU | All predictions, CPU | All predictions, GPU |
|---|---:|---:|---:|---:|---:|---:|
| Learned positions | 149,988,917 | 309,892 | 625.0 ms | 35.2 ms | 155.0 ms | 128.9 ms |
| Last six bytes | 149,988,917 | 309,892 | 435.5 ms | 10.3 ms | 154.2 ms | 39.9 ms |
| Six older bytes | 150,073,133 | 310,066 | 450.8 ms | 10.4 ms | 144.8 ms | 40.1 ms |

Choosing positions ran on the CPU and took 0.37 s for one search. That is not included above. The learned model's prediction times include the free writing. Each time was measured once, so treat it as approximate. Board energy was unavailable, so there is no energy result.

## Run

| | |
|---|---|
| Status | complete |
| Reviewed code | `cfde760518cada7b43892b2575b57b696c3087a3` |
| Tests | All 54 passed, 27 shared and 27 new, none skipped |
| Smoke check | 6,483,456 integer votes identical on CPU and GPU, reference digest matched, 45 s estimated for the full stage |
| CPU and GPU comparison | All 3 trained models were identical, and so were all 29,416,086 integer votes in the full run |
| Review | Recomputed the comparisons and decisions from the saved record. It did not repeat the training |
| Seeds | 17399800 for smoke, 17400000 for the full run |
| Versions | python 3.12.3, numpy 2.3.5, torch 2.16.0+cu132, cuda 13.2, NVIDIA GeForce RTX 4090 |
| Time | 4.44 s for the full stage, 14 s in all including tests and review |
| Peak memory | 990 MiB CUDA reserved, 1,840 MiB host |
| GPU lock | Held for the whole batch from outside the runner, which does not take it itself |

## Limits

- The test documents come from the same project as the training ones and share words and formatting. This says little about other kinds of writing.
- It predicts bytes. It was not tested on meaning.
- People chose to use six positions.
- The loss cannot be compared with 071, which used a simpler 27-character alphabet.
- It trained once, so the errors shown do not cover a different training run.
- No neural network was compared.
- No correction was made for multiple comparisons.
