# 070–072 · One integer learner for digits, text and motion

[Learning rule](shared_tables.py) · [Runner](shared_run.py) · [Arithmetic checks](shared_audit.py) · [Smoke fingerprints](shared-results/cpu.json) · [Prior motion results](HORIZON-RESULTS.md)

Can the same fitting and prediction code learn from an image, a line of text and a moving pile of sand? Each task trains its own tables from scratch. We supply the grouping of inputs. The model learns what outcomes each group predicts. A pass on all three would support reuse of this algorithm across the three chosen settings. It would leave transfer of weights, learning the representation itself and performance against neural networks open.

| Study | One example contains | Output | Unit of comparison |
|---|---|---|---|
| [070](shared_digits.py) | 784 thresholded pixels | One of ten digit labels | One test image |
| [071](shared_letters.py) | Eight previous characters | The next character | One held-out document |
| [072](shared_sand.py) | Nine palette codes from one frame | The center pixel in the next frame | One board over 24 steps |

## Shared architecture

The [067 learner](RULES.md) added integer table entries to predict continuous changes. Here we extend that idea to categorical outcomes and joint inputs. The tables store class votes computed from counts. This replaces 067's repeated residual fitting. There is one implementation for all tasks. The only inputs to training are an integer feature array, labels, groups of column indices and the two alphabet sizes.

1. A group of columns defines an ordered context. Pack the inputs as digits in the input alphabet's base, up to 60 bits. Distinct tuples have distinct addresses. Keep only keys observed in training.
2. Count outcomes at each address. Let c be the count for one output class, s the total at that address, and w the number of input columns in the group. Store one integer vote per class, computed as `floor(65536 × c / (s + 2)) × 2^min(w − 1, 10)`. This gives longer joint contexts more weight. The two extra counts dampen rare contexts.
3. Start each class at `1 + floor(65536 × class count / training rows)`. Add the vote from each matching table. Unseen keys contribute zero. Choose the highest score, with ties going to the lowest code. The strictly positive scores also allow probability evaluation by normalizing their sum.

All three tasks use the same scale, smoothing and width rule. Each has a control using every individual input separately and a control using identical joint contexts with training labels permuted. The singleton comparison includes the change in number and weight of groups. No neural network, backpropagation, dense matrix products or floating-point model updates are required. Array indexing, sorting, counting and integer addition, multiplication and division do real work. The harness uses floating point for evaluation, timing and generating fixtures where needed.

## Decisions fixed before scoring

Each comparison uses paired differences on the same evaluation units. Positive gains favor the primary method. One standard error is the sample standard deviation of the differences divided by the square root of the number of units. Greater than two standard errors is supported, less than minus two is adverse, otherwise inconclusive. Use unrounded values without multiple-testing correction. These are descriptive comparisons conditional on a single fit. They do not measure training-set variation. Report the separate outcomes even if the combined goal fails.

### 070 · Handwritten digits

Use the four original MNIST gzip archives under `runs/mnist/`, authenticated against the compressed sizes and SHA-256 values in [the adapter](shared_digits.py) from the [TFDS manifest](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/url_checksums/mnist.txt). No network access from the program. The smoke and pilot IDX files contain generated shapes, only to check the pipeline. A missing real dataset cannot produce a scored result.

Fit once on 60,000 images. The 10,000 test images enter scoring only. Threshold each unmodified 28 × 28 image at 128 inclusive. Use 81 overlapping 4 × 4 patches at stride three and two seeded partitions of the central 24 × 24 pixels into groups of 18 scattered bits. The resulting 145 tables vote on the digit. Supply all 784 pixel columns to the singleton control. Also compare integer squared distance to class centroids learned on the same bits, rounded to 1/255. All predictions precede decoding test labels.

Require at least 85% test accuracy and a supported per-image hit advantage against each control. Report 90% separately as a stretch target. Keep all four confusion matrices and the two discordant counts for each comparison. Seed streams 7001–7003 generate fixtures, 7004 defines scatter groups and 7005 permutes training labels.

### 071 · Character prediction

Use [81 pinned project documents](shared_text.json) from commit `bace033`. Hold out both design and results for DIRECT, TRAVEL, ROLLOUT, RULES and HORIZON. Fit on the other 71 files. Keep lowercase ASCII letters and collapse each run of other characters to one space, stripping the ends. This is a technical corpus with repeated terms and formatting. It measures in-domain character prediction.

Reset history at each document. Each target receives the preceding eight true characters. Read suffixes of lengths one to eight as separate groups. Alongside the two common controls use an add-one unigram and an add-one trigram on the same training windows. Stream 7101 shuffles labels. Report top-choice accuracy and mean negative log base two probability of the true character. Report separate scores on unseen eight-character contexts and overlap rates for lengths eight and 32. No online updates. After prediction, stream 7102 samples a 96-character free continuation from the fixed prompt “a bright”. Suppress the continuation if it includes a 32-character training span. Generation is illustrative.

Require pooled loss below 3 bits per character and supported loss reductions against all four controls, using ten equally weighted document differences. Also report sensitivity with each design and results pair averaged into a single family, leaving five units. Shared language between documents can make naive uncertainty estimates optimistic.

### 072 · Two falling-sand worlds

Two synchronous simulators use three visible colors for empty space, grain and wall. Each grain falls if it can. A blocked grain can slide diagonally if the adjacent side and destination are empty. One simulator slides right and the other slides left. The generator supplies the examples. The predictor gets neither the motion code nor a drift flag.

Stream 72001 draws 576 initial 16 × 16 boards. Generate one successor under each law from each board, 147,456 labels per law. Use a 3 × 3 context, the four 2 × 2 quadrants, the cross and the center. Copy edge pixels for padding. Train separate right and left tables with these same contexts. Train singleton and shuffled controls on the right world, using stream 72003 for shuffling. Also include a static copy of the initial frame.

Stream 72002 supplies 16 new 64 × 64 boards. Generate 24 steps from predictions alone, including the rim and the walls. No mass correction, feedback or retries. Freeze all five forecast arrays and their digests before simulating test futures. Score every forecast against both laws.

For each board over all times, divide the number of correctly predicted changed cells by the number of cells where either the prediction or truth differs from the initial frame. Average these ratios equally over boards. Static scenery cannot inflate this change score. Also report the last frame, changed-cell accuracy, overall pixel accuracy, per-color counts, mean class recall, absolute relative grain-count error, complete board sequences and accuracy where the two laws disagree. Save board zero by index, including misses.

- **Motion** requires a mean change score of at least 0.60 under each model's own law, plus supported right-world gains over singleton, shuffled and persistence.
- **Law specificity** requires a supported advantage for the matching tables over the opposite tables in each world separately. Both checks must pass.

## Computation and review

| Study | Smoke seed | CPU pilot seed | Reserved full seed |
|---|---:|---:|---:|
| 070 | 16899800 | 15150070 | 16900000 |
| 071 | 16999800 | 15150071 | 17000000 |
| 072 | 17099800 | 15150072 | 17100000 |

The GPU and NumPy CPU each fit from the same examples. Check digests of the entire trained table layout and compare every integer score directly on both paths. A single mismatch stops the run. The CUDA result supplies each scored prediction. The [audit](shared_audit.py) independently reconstructs the main decisions from aggregate counts and document scores with absolute tolerance 1e-12 on derived statistics. The review stage rereads the records and checks linkage. It never retrains on test data.

The deployment byte count includes a four-field uint32 header, int64 prior, and for each group two uint32 dimensions, uint16 column IDs, sorted int64 keys and int32 class votes. Working memory, code and training data are separate. Report CPU and GPU fit and total prediction times separately with synchronization and array transfers included. These are single-run observations, unsuitable for broad performance claims. If an existing single-GPU NVML cumulative counter is available, the energy delta covers the entire board during the task including CPU checks and other display activity. Missing or non-increasing counters give null. This cannot isolate model energy.

Use the pinned Python environment in [COMPUTE.md](../COMPUTE.md). A smoke projection scales observed seconds by 1.5 times the approximate maximum growth in example counts and adds 30 seconds. Stop before full if it exceeds six minutes. Jobs are short, start once and have an eight-minute stage watchdog plus an outer time limit in the requests. No automatic retries. Test locally without CUDA or external datasets from the repository root, using a fresh output directory per run.

~~~sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s binary -p 'test_shared*.py' -v
python binary/shared_run.py --study 072 --stage smoke --device cpu --out runs/sand-smoke
python binary/shared_run.py --study 072 --stage pilot --device cpu --out runs/sand-pilot
~~~

## Exploratory byte prediction

[CPU experiment](byte_pilot.py) · [Saved output](shared-results/byte-pilot.json) · [Earlier signed byte experiment](SENSES.md)

Could an action byte change the model's imagined future? In the earlier study the targets were two final outcomes. Here a record has 256 raster bytes, one drift command and 256 future raster bytes. We give the model the geometry and score 256 possible byte values. The palette uses only values zero through two. The structured model can emit a whole frame in parallel because every forecast uses a neighborhood from the previous frame and the chosen action. The sequential comparison receives only the preceding one to six bytes. It is a weak reference with no access to the prior frame at the corresponding position for most targets.

For this separate development check, seed 15159300 supplies 288 training boards and 16 new boards. Each test starts two eight-frame free forecasts with opposite constant commands. All forecasts are saved in memory before the reference is run. Reproduce with `python binary/byte_pilot.py`.

| Forecast | Correct bytes where commands give different futures | Entire eight-frame paths exact |
|---|---:|---:|
| Patch and command | 5,885 / 6,092 | 6 / 32 |
| Patch alone | 3,046 / 6,092 | 0 / 32 |
| Last one to six bytes | 1,523 / 6,092 | 0 / 32 |
| Copy last frame | 3,046 / 6,092 | 0 / 32 |

The joint model got both answers right at 2,839 of the 3,046 differing positions. Only one board had both full paths exactly right. The 256-class table layout cost 12,528,612 bytes. The pilot demonstrates action-dependent prediction with a supplied layout, leaving discovery of the byte structure open. A stronger follow-up would learn the useful offsets from training streams, then test unseen boards, changing commands and wrong-offset controls.
