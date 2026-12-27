# 146 · Which patterns can a drawing memory share?

[Research guide](RESEARCH-GUIDE.md) · [Original sketches](../results/pictures/report.md) · [Contextual equivalence](../docs/context.md)

This study separates two questions. Can we represent the same predictor with fewer bytes? Can other animals teach us anything useful about an unfamiliar one? A compact table alone cannot answer the second question.

## A. Preserve the complete count model

[The legacy model](picture_memory.py) updates a parent ink probability p with

~~~text
F(p) = (K + t p)/(N + t)
~~~

At a fixed trust t > 0, two cells have the same effect on **every** parent if and only if their pairs (N,K) match. Equal slopes t/(N+t) force equal N. Equal intercepts then force equal K. For t = 8 and p = 1/4, one inked dot out of two gives 3/10, while two out of four give 1/3. Equality of unweighted frequencies would erase this distinction.

Equal pairs can have different answers when the incoming probabilities differ. Keep each key, style and parent path. Sharing applies to the update, with one dictionary per block of up to ten styles of a single animal. New observations would require changing only the affected key's reference. This study archives a frozen model.

The 0, 2, 4 and 7 bit counters are exact sums of 10 bit counters with the corresponding **low** bits fixed. [The codec](counts146.py) stores only occupied leaves. Two matched archives use identical 16-bit context codes, row lengths, adaptive unsigned counts, style frequencies and framing. One stores both counts per leaf. The other looks up both counts by ID. Report header-inclusive payloads before general compression, then file bytes including all frames after zlib level 1. Always compare both archives. Report dictionary entries summed over blocks, not as global distinct pairs.

The published fit has 94,671,650 occupied cells across all levels. Even if all were leaves, the sparse payload could use at most 10 bytes per leaf plus 1,568,000 row-length bytes, 4,000 style-frequency bytes and 2,900 header bytes. This gives an upper bound of **948,291,400 bytes** versus 7,357,056,000 dense count bytes. It applies to the recorded fit. Fixed rules and class order are supplied by code in both representations. A more demanding reference stores bit-packed training sketches and one byte of style assignment each in class order, 69,300,000 payload bytes, and rebuilds counters on demand.

Verify every leaf from both saved files against the dense source. Reconstruct each lower level and compare every integer. In the GPU study restore those values to the original model, then compare digests for all five sets of unaggregated shift-specific class scores and all 800 drawing grids generated with seed 5 and sharpness 1.4. Any discrepancy fails the integrity check. The original GPU path uses floating-point clustering and inference. The archive is integer-only. The reference reader expands back to dense arrays, so archive savings do not establish a reduction in live GPU memory or faster inference.

## B. Test transfer on fresh sketches

[The CPU learner](strokes146.py) uses one style per class. All learning and inference use integer counts and probability millionths, with half-up rounding. Logs and standard errors are evaluation only. This is a separate predictor from the 100-style GPU reference.

Hold out each of ten animals as a target. Keep exactly 8, 32 or 128 nested training sketches of that animal. Pool 1,024 examples from each of the other nine animals. Each table entry predicts the next dot from ten earlier dots in scan order. Compute all probabilities before accessing the dot being scored. Compare four versions on the same fresh examples.

| Version | Prior before the last update |
| --- | --- |
| Local | Target animal, same position, up to seven nearby dots |
| Target pooled | Average the local estimate and the target's own position-independent estimate |
| Aligned | Average the local estimate and the other animals' position-independent estimate |
| Shuffled | Same donor table with patterns permuted within groups matched for left dot, upper dot and total ink |

The pooled estimates use (K+1)/(N+2). The last target update has trust 8. The donor table uses 8,192 extra bytes, the same as the pooled target control. Each shared table encodes local stroke tendencies. There are no part labels.

**Prediction check.** At 32 examples, report bits per pixel averaged equally over animals. For each control report its loss minus the aligned loss. Show the mean against all three controls and the number of animals helped and harmed. Report example-level paired errors within each animal. Between-animal errors are descriptive since donor pools overlap. Treat 8 and 128 as secondary. If shuffled sharing works just as well, the improvement could be due to extra data or smoothing. Even successful transfer here leaves the existence of shared ears or heads untested.

The permutation seed for each animal is its zero-based index in the original order. In that order of shuffled data, use training from [1400, 71400), untouched transfer tests [71400, 71656), and the original comparison tests [0, 1000) only for checking preservation. Smoke uses the development split beginning at 1000. Donor shuffling uses seed 146031. No evaluation examples are added to any training pool.

## C. Draw from a blank page

The [drawing comparison](draw146.py) asks if better forecasts carry through to recognizable pictures. At each training budget, each method draws 80 images of each of ten animals. The 9,600 drawings are all scored. Methods and budgets for one animal use the same 80 grids of uniform integer thresholds with seed 146200 plus its class index. Each method uses its own previously generated dots, without sharpening or access to a test sketch. Each new grid is accepted once. No selection, restarts or post-processing. The first three attempts per method and animal at 32 examples go into drawings.png. Its headers count all 800 attempts per method.

The [independent judge](judge146.py) receives a separate balanced bank of 4,096 real sketches per animal from permutation indices [71656, 75752). It finds 15 nearest examples by the fraction of shared ink in the union of both drawings. Equal overlap at the cutoff splits the remaining votes evenly. Tied winning classes, blank pages and zero overlap count as misses. Record blanks, rejections, within-batch duplicates and exact matches to the target training examples. Also report the judge's performance on the 2,560 real transfer test sketches. This judge is a proxy for recognizability. Its reference bank and tie policy differ from the original pictures report.

**Decision rule agreed [before the run](../desk/146.md).** Keep prediction and drawing separate. At 32 examples, label an endpoint ahead if aligned wins on average against all three controls. Call it supported only if it is ahead and each comparison passes a two-sided exact paired sign test at 0.05. Drop tied pairs. For prediction, use the ten differences in mean loss by animal. For drawing, compare correctness for every matched attempt, conditional on these fitted models and the judge. Also show an animal-level sign test for drawing. Report both endpoints including negative results. The donor pools overlap and there is only one training subset per budget and species. This is evidence for these tasks, with no claim of a population-wide effect. Smoke scores are diagnostic only. Smoke uses six draws per animal, seeds 146100–146109 and judge rows [1040, 1072).

## Run from the project root

Use a checkout containing bdf76f21fd8e84773428c690f391b6b79c4e6939. Use Python 3.12, NumPy 2.3.5 and the existing picture environment’s Pillow for the comparison sheet. Public checks use the existing [packed rabbit records](../results/pictures/rabbit-attempts.json). Output directories must be new.

~~~sh
python -B -m unittest discover -s binary -p 'test_*146.py' -v
python -B -m binary.pictures146 --out runs/146-public
~~~

Local diagnostic on the 80 generated rabbits, with the style IDs recorded by the generator. These are a new recount of outputs. The original 700,000 training sketches remain private. There were 53,710 nonempty leaves and 59 dictionary entries across ten blocks. All counts matched at all levels.

| Form | Before zlib | File bytes |
| --- | ---: | ---: |
| Sparse leaves | 372,330 | 46,879 |
| Shared updates | 318,738 | 45,505 |

That is 14.4% less before zlib and 2.9% less on disk. The 80 input grids plus their style IDs would take just 7,920 bytes packed. Most of the original dense allocation in this tiny example is empty. Do not extrapolate the sharing gain to the full fit.

For the private comparison use the existing Quick, Draw! folder and the picture environment with PyTorch and CUDA. The folder contains ten unmodified .npy files named for the animals. Run the smoke check first, then one full run with the same code.

~~~sh
python -B -m binary.pictures146 --folder "$QUICKDRAW_FOLDER" --out runs/146-smoke --smoke
python -B -m binary.pictures146 --folder "$QUICKDRAW_FOLDER" --out runs/146-full
~~~

Keep all archives, original pictures, paths and logs local. The small summary.json includes the complete transfer comparison, resource usage, revision, integrity checks and both archive sizes. The CPU results and generated comparison sheet are saved before the GPU reference starts. The sheet shows only generated images. Report any failed check without replacing it with a successful retry.
