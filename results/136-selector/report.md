# 136 · Can the model tell when to change strategies?

**Missed two of eight required checks.** The trained selector caught **4 of 522** cases where 135's fallback lost to 134 on fresh scattered worlds. It also made nine harmful switches. On unfamiliar shapes it caught **30 of 126** losses and made six harmful switches. That improved on the fallback, but using 134 everywhere still gave the lowest mean error of the three on those shapes.

[Protocol](protocol.md) · [Frozen code, model and pilot](https://github.com/trapperl/causal-spectrum/commit/ef21bad722c046d2f2cf30bdcef76eb452e5ccda) · [Trained model](model.json) · [Results](summary.json) · [Training replay](train-audit.json) · [Test replay](audit.json)

## What was learned

All primary strategies saw the same five boards, including the one extra observation chosen by [134](../134-adaptive/report.md). The learner chose between two completed maps.

* **Original 134** relies on the learned local table when measured signs contradict a shared relationship.
* **135 fallback** keeps a common relationship with a small exception rate if the contradictions are sparse and dispersed. When they cluster, it returns to 134 across the whole board. This was a secondary strategy in [135](../135-exceptions/report.md#why-the-patch-test-failed).
* **136 selector** estimates how many incorrect forecast cells switching from fallback to original will save. It switches only on a positive prediction when the maps differ.

We trained on 8,192 fresh worlds. The two candidate maps differed in 5,008. Those were the training pairs for the primary selector. It learned from differences in 16-step errors on the same private future. It could use 49 features from public observations, including estimates from hiding some measured signs, comparing the two maps and simulating their disagreements using [133's influence calculation](../133-influence/protocol.md). The true map, family name, scored starting board and future commands were unavailable when choosing. We kept the 5,724-byte base table fixed.

The [integer learner](../../binary/trees136.py) fitted 32 shallow trees. The primary tree ensemble occupies 2,976 bytes of compact JSON, excluding the feature schema, auxiliary models, base table and program. [The full artifact](model.json) contains the weights and input names for all four fits.

## Held-out results

Mean errors count wrong cells across 16 self-fed forecasts, out of 9,216 per world. Lower is better. There were 14,336 independent test worlds in all.

| Stream | Worlds | 134 | 135 fallback | 136 selector | Perfect paths with 136 |
|---|---:|---:|---:|---:|---:|
| Scattered, 36 exceptions | 4,096 | 876.40 | **744.68** | 744.94 | 0 |
| New shapes, 36 exceptions | 4,096 | **370.27** | 374.43 | 373.33 | 20 |
| Single exception | 2,048 | 123.19 | 74.86 | 74.86 | 631 |
| One 6 × 6 patch | 2,048 | 286.39 | 286.39 | 286.39 | 39 |
| Familiar | 1,024 | 642.53 | 642.53 | 642.53 | 182 |
| Irregular transfer | 1,024 | 569.75 | 569.75 | 569.75 | 0 |

### Four required gains

Positive gain means fewer errors with the selector. Uncertainty is one paired standard error. A gain had to exceed two paired standard errors.

| Stream | Control | Errors avoided ± SE | Wins / ties / losses | Check |
|---|---|---:|---:|---|
| Scattered | Original | +131.463 ± 1.979 | 3,464 / 114 / 518 | Pass |
| Scattered | Fallback | −0.266 ± 0.140 | 4 / 4,083 / 9 | Miss |
| New shapes | Original | −3.061 ± 0.434 | 26 / 3,974 / 96 | Miss |
| New shapes | Fallback | +1.096 ± 0.274 | 30 / 4,060 / 6 | Pass |

The scattered increase over fallback was within two paired standard errors. On new shapes the loss relative to 134 exceeded that threshold. All four remaining checks allowed at most 1% more errors than fallback. The selector made no switches in those four streams, so all passed by exact agreement. No perfect-path count changed relative to fallback.

## Did we recognize the cases where 135 was wrong?

The 502 historical losses motivated the study. The new scattered sample contained 522 such losses. We did not reuse the old worlds.

| Decision or outcome | Scattered | New shapes |
|---|---:|---:|
| Different candidate maps | 4,025 | 158 |
| Worlds where switching would have helped | 522 | 126 |
| Switches made | 13 | 36 |
| Helpful / harmful | 4 / 9 | 30 / 6 |
| Incorrect cells saved by helpful switches | 212 | 4,972 |
| Incorrect cells added by harmful switches | 1,302 | 484 |
| **Net incorrect cells saved** | **−1,090** | **+4,488** |

An oracle choosing the better completed forecast after seeing the private future could save at most 27,824 errors over fallback on scattered worlds, **0.91%** of its error total. Although the candidates differed on 98.3% of those worlds, the selector did not capture the available savings. Original had much higher average error there.

On new shapes the two maps differed only 3.9% of the time. A perfect choice could save 19,170 errors over fallback. The selector recovered 23.4% of that opportunity. Against the stronger fixed strategy on this stream, original 134, even the oracle could save only **0.524 errors per world**. The oracle is a diagnostic upper bound for these two options. It never participates in selection.

![Two practice switches that predicted similar gains but produced opposite outcomes](examples.svg)

These [practice examples](../../binary/plot136.py) were chosen to illustrate the uncertainty of an individual decision. They contribute no test observations.

### What changed across shapes?

All three families were absent from training. Each world contains 36 exceptions. Positive totals below count cells saved over fallback.

| Shape | Worlds | Different maps | Helpful / harmful switches | Net saved |
|---|---:|---:|---:|---:|
| Thin horizontal or vertical band | 1,392 | 26 | 5 / 1 | 916 |
| Four separated 3 × 3 patches | 1,375 | 130 | 25 / 5 | 3,572 |
| Irregular connected region | 1,329 | 2 | 0 / 0 | 0 |

Most savings came from several separated patches. On irregular connected regions the fallback and original were almost always identical. This limits what any selector between those two strategies can do.

## Other trained choices

**Fewer inputs.** A second model trained on the same pairs used only 14 counts and geometry features. The full selector saved 0.446 ± 0.211 errors per scattered world and 0.274 ± 0.198 per new-shape world versus that smaller input set. This comparison changes several features together. It cannot isolate the value of simulated influence alone.

**Removing the cluster restriction.** The free selector could choose between 134 and the count-based map even when the fallback would have forced 134. That gave it 7,418 distinct training pairs. It saved 1.194 ± 0.363 errors over fallback on scattered worlds but added 5.976 ± 0.770 on new shapes. The available choices and the training data both changed. Always using the count option when eligible scored 742.77 errors per scattered world, slightly below the free selector’s 743.48. On new shapes that same count rule scored 461.34 against 380.40 for the free selector.

### Which worlds most need an observation?

A separate model used the first four boards to decide which 24 of every 32 worlds should get the fifth. The group decisions were locked before any fifth reply. This arm always used the fallback to finish from the available readings. The comparison is the exact expectation under a uniform random allocation of the same 24 observations. Standard errors use 32-world groups because the shared budget couples choices.

| Stream | Random allocation | Learned allocation | Errors avoided ± SE | All 32 receive a fifth board |
|---|---:|---:|---:|---:|
| Scattered | 862.88 | 858.95 | 3.93 ± 1.14 | 744.68 |
| New shapes | 556.74 | 536.21 | 20.53 ± 1.56 | 374.43 |
| Single | 253.56 | 224.80 | 28.76 ± 2.08 | 74.86 |
| Patch | 480.60 | 458.23 | 22.38 ± 2.19 | 286.39 |
| Familiar | 821.13 | 808.92 | 12.21 ± 2.81 | 642.53 |
| Transfer | 760.04 | 756.72 | 3.32 ± 3.51 | 569.75 |

The allocation gains exceeded two paired standard errors on five streams. Transfer was inconclusive. On new shapes the reduction was 3.69% for equal spending. Giving every world the extra observation still achieved substantially fewer errors in every stream. This was a secondary comparison against random allocation. A simple uncertainty ranking remains an important control for an independent follow-up.

## CPU cost and verification

Training took 61.56 seconds, including generation of the training examples. Test evaluation took 101.68 seconds. Peak resident memory was 51 MiB for training and 39 MiB for evaluation. We used one CPU thread on Linux x86-64 with Python 3.12.16 and NumPy 2.3.5.

The [timing script](../../binary/cost136.py) timed both strategies on the same practice worlds, alternating which went first. The [raw timings](cost.json) include 64 worlds in each mix. Values below are median milliseconds per world. The extra time is the median of the paired differences.

| Practice mix | Different maps | 135 fallback | 136 selector | Extra time | 136 when maps differ |
|---|---:|---:|---:|---:|---:|
| Training families | 37 / 64 | 0.84 | 14.17 | 12.45 | 18.77 |
| New shapes | 4 / 64 | 0.85 | 4.49 | 3.59 | 14.03 |

The selector timing includes the four-board summary and both candidate maps. When the maps differ it also includes the withheld-sign checks, simulated futures using existing proxy draws and the tree decision. The new-shape timing for that case rests on just four observations. Both arms exclude input and proxy generation, board selection and replies, model loading, other learned decisions, readout, forecasting and scoring.

All 94 tests passed, including 26 for 136. The [training replay](train-audit.json) and [full evaluation replay](audit.json) reproduced the model and result digests exactly. They took 122.79 and 172.37 seconds respectively. The reference path checks the questions and completed maps against earlier implementations, traverses trees one row at a time and uses unpacked forecasts. The generator, features, fitting arithmetic and metric definitions are shared. See the [replay commands](protocol.md#freeze-and-verification). To check the illustration and repeat the practice benchmark, run these commands from the repository root with the same thread settings.

~~~sh
python binary/plot136.py | cmp - results/136-selector/examples.svg
python binary/cost136.py results/136-selector
~~~
