# 165 · Reader taught by a frozen 8B teacher: result

**Verdict: no.** At fixed teacher decisions, the teacher's binary word codes did not improve the integer reader. Student minus surface, overall token F1: **+0.04 points**, paired 95% article interval **−0.36 to +0.41**. The upper endpoint is below the +1.00 point bar, so the practical benefit fails under the [165 rules](../../desk/165.md). The run itself completed cleanly, ran once and used all 11,873 development questions.

**The owner's shared-context walk:** student minus no_walk was +0.28 F1 (−0.14 to +0.71) and +0.43 exact match (+0.04 to +0.81). That is a small positive direction, well under one point. It is descriptive only.

## Scores (all 11,873 SQuAD 2.0 development questions, percent)

| Arm | Overall EM | Overall F1 | Answerable F1 (5,928) | Unanswerable EM (5,945) | Abstained |
|---|---:|---:|---:|---:|---:|
| student (Qwen decisions, codes, walk) | 13.81 | 19.28 | 35.78 | 2.83 | 2.12 |
| surface (Qwen decisions, no codes) | 13.58 | 19.23 | 35.67 | 2.84 | 2.21 |
| no_walk (Qwen decisions, codes, no walk) | 13.38 | 19.00 | 35.65 | 2.39 | 1.85 |
| human (human labels on matched rows) | 20.05 | 24.34 | 33.97 | 14.74 | 12.21 |
| v6 (earlier reader) | 25.21 | 27.23 | 9.61 | 44.79 | 44.69 |
| nearest (one token near question words) | 5.42 | 7.41 | 9.25 | 5.57 | 0.00 |

## Paired differences, student minus each arm (points, 95% article bootstrap, 2,000 draws, 35 articles)

| Against | Overall F1 | Answerable F1 | Unanswerable EM |
|---|---|---|---|
| surface (primary) | +0.04 (−0.36, +0.41) | +0.10 (−0.47, +0.68) | −0.02 (−0.52, +0.49) |
| no_walk | +0.28 (−0.14, +0.71) | +0.12 (−0.58, +0.89) | +0.44 (+0.07, +0.83) |
| human | −5.06 (−6.13, −4.15) | +1.81 (+0.87, +2.83) | −11.91 (−13.31, −10.49) |
| v6 | −7.95 (−9.86, −6.16) | +26.17 (+24.01, +28.39) | −41.97 (−44.19, −39.61) |
| nearest | +11.87 (+10.72, +13.02) | +26.53 (+24.45, +28.45) | −2.74 (−3.80, −1.56) |

- Neither protected split dropped more than one point against surface.
- **Teacher-trained readers almost never abstain** (about 2%), so they score poorly on unanswerable questions. The human-label arm abstains more and wins overall. On answerable questions the student beats human labels by 1.8 F1.
- V6 scores highest overall only because it abstains on 45% of questions. Its answerable F1 is 9.6.

## Teacher and training counts

- Qwen3-8B at the pinned revision, BF16, greedy, no thinking. 32,768 training questions: 24,189 quoted answers, 6,743 explicit abstentions and 1,836 unusable rows (over-length, unterminated or outside the passage). **Usable: 94.4%** (bar 80%).
- Student fit: 30,932 distilled rows, 277 alignment failures (294 for human), 91,883 coded word types, 35,559 shared-context rows. Abstention gate fitted on 6,234 calibration rows, with 18,924 gate nodes (surface 19,888, no_walk 19,212, human 22,630).
- Data: 32,768 training questions from 442 articles (11,161 unanswerable), and 113 duplicates dropped. Development: 35 articles, 11,873 questions (5,945 unanswerable), no reserved references. V6 input refusals: 0.

## Run

- Commit `385b9bc4b2d2926afcf5578858747db8c501026b`. One RTX 4090 (24 GiB, about 2.1 GiB held by the display). Python 3.12, torch 2.16.0+cu132, NumPy 2.3.5, transformers 4.57.3, accelerate 1.12.0, tokenizers 0.22.1, safetensors 0.7.0, huggingface-hub 0.36.0.
- Staging took 5.5 minutes, and every file matched its pinned digest. The 64-row smoke passed and forecast 2.0 hours remaining. The driver's actual time was 81.4 minutes, of which the teacher took 79.5. Each student fit took about 10 s and evaluation 42 s.
- Teacher GPU peaks: 17.24 GB allocated and 18.20 GB reserved, under the 19 GiB cap. Host peak RSS: 4.7 GiB. Working files: 16.75 GB.
- Digests: SQuAD train `68dcfbb9…de002`, dev `80a5225e…182d8`. Base checkpoint `ca2c5085…1ed709`. Teacher answers `1bef0463…932a3`, codes `d1d290ee…cdf86a`. Student `913515a9…d5cd3`, surface `16bd0a04…159616`, no_walk `cd09a89a…38b97`, human `f7aca01d…3ba0e`. Predictions `96d35822…b2fb4`, metrics `8d8859b1…6b80f`.
- Weights, inputs, codes, predictions and checkpoints stay local. [metrics.json](metrics.json) has the aggregate scores in millionths.

**Next, per the protocol:** keep the simpler effective reader. Inspect teacher failures and wrong boundaries before spending more GPU time. The low abstention rate of every teacher-trained arm is the clearest weakness.
