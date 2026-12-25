# A trained transformer and Causal Spectrum on the same 32-move goals

**The transformer-guided planner reached 32 of 32 new goals. Causal Spectrum reached 30 and used 35.3% less CPU time.** All three transformer initializations reached 32. Only two independent worlds separated the primary pair. The two-sided paired test gives p = 0.50, so this is an inconclusive accuracy comparison. The same 32 worlds served all three starts.

[Protocol](protocol.md) · [Frozen code and checkpoints before scoring](https://github.com/trapperl/causal-spectrum/commit/c1c26b17b195d34a510dff94c3ab14525fb175d8) · [New worlds](fresh.json) · [Earlier worlds](previous.json) · [Try the replay](#reproduce) · [Roadmap](../../../ROADMAP.md)

## What made the difference?

The main difference was in the paths kept **before** the final editing pass. With the same initial plan and search tools, the integer method found 20 exact routes before edits. The primary transformer found 31. Local edits closed ten of those gaps for Causal Spectrum and one for the transformer. That makes the neural ranking useful on these problems even though the final paired comparison is too small to establish a general advantage.

The four goals solved by Basic needed no retry. On the other 28, the primary transformer made 387 ranking decisions over 33,686 candidates. All five methods predicted every cell correctly along every path they returned in this set. The remaining errors were failures to find a successful command sequence.

**See it in the replay.** Choose world 22 (seed 61370421) or 23 (61370422). The fixed planner ended eight and 86 cells away respectively. The transformer reached both goals. World 7 (61370406) is a useful contrast. The primary transformer and Causal Spectrum selected different commands and both succeeded. The evaluator checks where the pieces land, so it accepts alternate solutions.

## New worlds · primary result

| Planner | Exact / 32 | Before edits¹ | Full run¹ | Wrong end cells | Perfect forecasts | Fallbacks | No answer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basic | 4 | 4 | 4 | 2246 | 32 | 0 | 0 |
| Causal Spectrum | 30 | 20 | 30 | 94 | 32 | 0 | 0 |
| Transformer 211 | 32 | 31 | 32 | 0 | 32 | 0 | 0 |
| Transformer 419 | 32 | 30 | 32 | 0 | 32 | 0 | 0 |
| Transformer 827 | 32 | 30 | 32 | 0 | 32 | 0 | 0 |

¹ Before edits and full run count exact outcomes without the deadline. Wrong end cells counts mismatches across all accepted endpoints, with a maximum of 576 per case. Perfect forecasts require all 32 intermediate and final boards to agree with independent execution. A fallback uses a completed first plan if a retry is late.

| Planner | CPU total (s) | Median (ms) | p95 (ms) | Hits / CPU s | Cold wall (ms) | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Basic | 11.35 | 340 | 493 | 0.35 | 393 | 27.84 |
| Causal Spectrum | 19.58 | 623 | 898 | 1.53 | 295 | 39.39 |
| Transformer 211 | 30.27 | 1016 | 1491 | 1.06 | 283 | 39.39 |
| Transformer 419 | 31.99 | 1005 | 1670 | 1.00 | 351 | 39.49 |
| Transformer 827 | 30.58 | 886 | 1649 | 1.05 | 389 | 39.49 |

| Planner | Median wall (ms) | p95 wall (ms) | Attention calls | Branches ranked by neural net | Extra hits from edits |
|---|---:|---:|---:|---:|---:|
| Basic | 341 | 498 | 0 | 0 | 0 |
| Causal Spectrum | 627 | 902 | 0 | 0 | 10 |
| Transformer 211 | 1022 | 1496 | 387 | 33686 | 1 |
| Transformer 419 | 1011 | 1675 | 392 | 34179 | 2 |
| Transformer 827 | 893 | 1663 | 392 | 34112 | 2 |

Each competitor used one numerical thread in its own persistent process on the same AMD EPYC 9V74 CPU with ordinary system RAM and no GPU. Only one decision ran at a time. Each worker had a 1 GiB virtual address-space ceiling and 2.5 seconds of process CPU time per case. The clock included decoding, updating memory from the eight replies, searching and encoding forecasts. Wall times include interprocess transport. Cold wall time measures launch through readiness, separately from inference. Peak memory measures the entire resident process. The machine ran Linux 6.18.64, Python 3.12.16 and NumPy 2.3.5. These server timings may differ on a laptop.

All methods had a 662-byte serialized memory for the current world and a 162-byte compiled prediction table. The neural competitor also loaded 231,748 bytes of float32 parameters per start, 309,540 bytes in each portable JSON checkpoint. The code, search buffers and interpreter count toward the resident memory measurements. Both peak memory measurements are close to 39 MiB.

## Previous 32 goals · replay

The primary transformer reached both goals missed by the [earlier guided run](../guided.md), including seeds 42852003 and 42852024. The other training starts both missed 42852005. Seed 827 also exceeded the CPU allowance on 42852006. Its successful late retry was discarded and the accepted first plan missed by 102 cells. All accepted paths had zero forecast errors.

| Planner | Exact / 32 | Before edits¹ | Full run¹ | Wrong end cells | Perfect forecasts | Fallbacks | No answer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Basic | 6 | 6 | 6 | 2182 | 32 | 0 | 0 |
| Causal Spectrum | 30 | 24 | 30 | 178 | 32 | 0 | 0 |
| Transformer 211 | 32 | 28 | 32 | 0 | 32 | 0 | 0 |
| Transformer 419 | 31 | 28 | 31 | 92 | 32 | 0 | 0 |
| Transformer 827 | 30 | 28 | 31 | 194 | 32 | 1 | 0 |

| Planner | CPU total (s) | Median (ms) | p95 (ms) | Hits / CPU s | Cold wall (ms) | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Basic | 17.50 | 487 | 1062 | 0.34 | 483 | 27.87 |
| Causal Spectrum | 23.93 | 732 | 1335 | 1.25 | 289 | 38.94 |
| Transformer 211 | 35.24 | 1060 | 2170 | 0.91 | 637 | 39.25 |
| Transformer 419 | 36.90 | 1143 | 2162 | 0.84 | 290 | 39.63 |
| Transformer 827 | 39.12 | 1203 | 2285 | 0.77 | 300 | 39.37 |

| Planner | Median wall (ms) | p95 wall (ms) | Attention calls | Branches ranked by neural net | Extra hits from edits |
|---|---:|---:|---:|---:|---:|
| Basic | 491 | 1075 | 0 | 0 | 0 |
| Causal Spectrum | 733 | 1340 | 0 | 0 | 6 |
| Transformer 211 | 1068 | 2185 | 359 | 31923 | 4 |
| Transformer 419 | 1144 | 2189 | 359 | 31871 | 3 |
| Transformer 827 | 1210 | 2288 | 359 | 31871 | 3 |

Timing varies with host load. We kept the first runs and report the earlier cases separately because those tasks were already visible during development. The deadline and column definitions are the same in both tables.

## Paired outcomes

On the fresh set, each transformer run and Causal Spectrum solved 30 together. The neural planner alone solved two. On the earlier set, seed 211 had the same split. Against seed 419 the two planners solved 29 together, Causal Spectrum alone solved one and the neural planner alone solved two. Against 827 the corresponding counts were 28, two and two. No transformer start missed a goal that Causal Spectrum also missed. Only the fresh comparison against 211 was designated primary. A miss by two of three trained models on the same previous problem is a reason to keep reporting variability across starts.

The fixed planner reproduced all 32 command sequences from the earlier guided run. All 320 accepted submissions across the two suites were checked in the separate simulator. None had even one wrong cell in its 32-frame forecast. Replay checks the hash of the forecast against the entire executed path and checks the actual final board distance. Training and validation did not consume any of these cases.

## What the transformer learned

All methods received the same eight reset observations and used the same frozen prediction graph. Basic searched 16 candidates at a time. On a miss the other methods retried with width 48, sharing the ending checks, impossible-path tests, samples, repair steps and budget. The difference is what happens when more than 48 branches compete for space.

Causal Spectrum uses a fixed integer score based on predicted occupancy and spatial errors. The challenger uses a **set transformer** trained to recognize promising branches. Each branch is a token. Its 32 features summarize the goal and 64 sampled continuations, including disagreement at cells, neighborhood errors and distances from the target. Attention lets one candidate's score depend on the others. The network ranks all competitors at once. The planner keeps the best branches and repeats. A quick success needs no neural call.

This comparison tests a real learned decision inside a shared planner. The transformer uses the existing motion model and search machinery. It does not learn the world from pixels or generate a 32-command answer in one pass. The fixed planner benefits from extensive earlier development. We make no claim of equal historical training costs.

### Training and validation

We used 384 independent training worlds with 5,408 sets of competing paths and 289,364 candidate tokens. Another 48 worlds provided 688 validation sets and 37,098 tokens. During training and validation we kept the demonstrated path alive. We also credited alternatives that reached the same endpoint using the demonstration's remaining commands. During competition the solver saw neither these paths nor any intermediate goals.

Every learned projection, attention head and feed-forward layer was optimized on CPU using [NumPy backpropagation](../../../binary/duel_transformer.py) and AdamW. We checked gradients against numerical differences. The selected network has three blocks, four heads, width 48 and 57,937 parameters. The smaller network has two blocks, four heads, width 32 and 17,921 parameters. Both are specialized for this search.

| Configuration and seed | Selected epoch of 5 | Initial loss | Selected loss | First choice successful | Kept a successful choice in top half | CPU seconds to train and validate |
|---|---:|---:|---:|---:|---:|---:|
| Two blocks · 211 | 4 | 4.565 | 2.0877 | 291/688 | 669/688 | 18.38 |
| Three blocks · 211 | 4 | 4.018 | 2.0868 | 289/688 | 666/688 | 41.34 |
| Three blocks · 419 | 3 | 4.407 | 2.0781 | 293/688 | 668/688 | 56.03 |
| Three blocks · 827 | 4 | 4.440 | 2.0862 | 298/688 | 668/688 | 41.56 |

Loss is the mean negative natural log of the total probability on demonstrated successes. The deeper model won narrowly by this criterion on seed 211. The smaller model retained three more known successes. The untrained primary network retained 386. Validation measures a decision with a known continuation present. The benchmark measures the entire search, including what happens after mistakes.

The [training log](training.json) records 305.24 and 70.83 CPU seconds generating training and validation cases. All four fits, including the size comparison and validation, used another 157.31 CPU seconds. These summed process times exclude historical research, the audit and test runs. Training and validation data generation overlapped. Peak resident memory was 131.0 MiB during example generation and at most 92.2 MiB per fit. Training process times include concurrent development activity and are not a deployment benchmark.

## Arithmetic

The [arithmetic check](arithmetic.md) covered all 4,097 fixed-point log entries, 65 smoothed costs, 2,048 local transitions and all 256 packed endpoints in four development cases. Using higher precision changed the top 16 candidates in 24 of 108 comparisons on identical frontiers. It changed one initial plan but none of the four final plans. That small check leaves open the effect of precision elsewhere. The neural model uses float32 weights and floating-point inference. The integer planner's bounds exclude training the historical graph, generating cases, timing and reporting.

## Reproduce

From this branch use Linux, Python 3.12 and NumPy 2.3.5. The first commands verify the saved execution paths and build the offline viewers without retraining. The next pair runs new timed comparisons without overwriting the saved records.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python binary/duel.py fresh --html CPU-Comparison.html
python binary/duel.py previous --html Previous-Goals.html
python binary/duel.py fresh --score my-fresh.json
python binary/duel.py previous --score my-previous.json
~~~

To retrain, use a separate checkout. The script writes the three checkpoints and training log in this directory. CPU and numerical library differences can affect both timings and training. Node enables additional JavaScript tests.

~~~sh
sh binary/duel_fit.sh ./training-work
python -m unittest discover -s binary -p 'test_duel*.py'
python -m unittest discover -s binary -p 'test_spectrum*.py'
python binary/spectrum_precision.py
~~~

[Training labels](../../../binary/duel_data.py) · [Token construction](../../../binary/duel_features.py) · [Trainer](../../../binary/duel_train.py) · [Decision worker](../../../binary/duel_worker.py) · [Evaluator](../../../binary/duel.py) · [Separate live chess practice](../../../binary/PRACTICE-CHESS.md)
