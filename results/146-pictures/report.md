# 146 · Can nine animals teach the model to draw a tenth?

**What was tested.** Sharing identical count updates reduced an already compressed archive from 117 MB to 100 MB. This was a storage test. The drawing transfer test used a separate local count learner.

**They taught it to predict pen strokes better, but not to draw better.** With 32 examples of a new animal, stroke habits from nine others improved next-dot prediction for all ten animals, against all three controls. The drawings went the other way. A separate judge recognized 236 of 800, against 344 for the plain learner that knew only the new animal.

[Summary](summary.json) · [Request](../../requests/146-pictures.md) · [Design](../../binary/PICTURES146.md) · [Agreed rules](../../desk/146.md)

| Question at 32 examples | Rule agreed before the run | Result |
|---|---|---|
| **Does it draw more recognizable animals?** | More correct than all three controls | **Not ahead.** Behind two of three |
| **Does it predict the next dot better?** | Fewer bits than all three, each with p ≤ 0.05 | **Supported.** 10 of 10 animals each time |
| **Can the big sketch memory be stored smaller with nothing lost?** | Every count, score and drawing identical | **Yes.** 7.36 GB became 100 MB |

## Drawing

![First three attempts by each method](drawings.png)

Every drawing counts. There were 80 for each animal and method, drawn with the same random numbers, with no picking.

| Recognized, of 800 | 8 examples | **32 examples** | 128 examples |
|---|---:|---:|---:|
| **Local**, this animal and this position only | 404 | **344 (43%)** | 308 |
| **Target pooled**, this animal's strokes from anywhere | 240 | 269 (34%) | 235 |
| **Nine animals**, the idea being tested | 281 | 236 (30%) | 234 |
| **Shuffled**, the same with strokes scrambled | 197 | 198 (25%) | 157 |

The judge recognized 1,610 of 2,560 new sketches by people (63%).

| Nine animals against, at 32 | Gained | Lost | Net | Sign test, 800 pairs | Animals better / worse | Sign test, animals |
|---|---:|---:|---:|---:|---:|---:|
| Local | 67 | 175 | −108 | < 0.001 | 2 / 8 | 0.11 |
| Target pooled | 70 | 103 | −33 | 0.015 | 1 / 7 | 0.070 |
| Shuffled | 115 | 77 | +38 | 0.007 | 8 / 2 | 0.11 |

- **Real stroke habits beat scrambled ones,** so the other animals did supply something meaningful.
- **Any pooling across positions made the drawings less recognizable** than the local learner at 32 examples, even when the strokes came from the same animal.
- **At 8 examples** nine animals beat target pooling, 113 gained and 72 lost (p = 0.003), but still trailed local by 123.
- No drawing was blank. None repeated another by the same method for the same animal and number of examples, and none exactly copied one of the 8, 32 or 128 sketches of its own animal that it learned from. Drawings were not compared across methods or with the other animals' sketches. The judge declined to name an animal for 96 local, 112 target pooled, 137 nine-animal and 152 shuffled drawings.

## Next-dot prediction

Average bits per dot on 256 fresh sketches of each animal. Lower is better.

| | 8 examples | **32 examples** | 128 examples |
|---|---:|---:|---:|
| Local | 0.495 | 0.375 | 0.321 |
| Target pooled | 0.344 | 0.300 | 0.278 |
| **Nine animals** | **0.323** | **0.295** | **0.277** |
| Shuffled | 0.358 | 0.331 | 0.310 |

At 32 examples, nine animals saved 0.081 bits against local, 0.036 against shuffled and 0.005 against target pooled. Each was better for all ten animals (p = 0.002). **The gain over the strongest control is steady but small, 1.8%.** It was 6.1% with 8 examples. With 128 it was 0.2%, with eight animals better and two worse (p = 0.11). Other animals help most when examples are scarce.

## Each animal at 32 examples

Drawings recognized of 80, bits per dot, and new human sketches recognized of 256.

| | Local | Target | **Nine** | Shuffled | Local bits | Target bits | **Nine bits** | Shuffled bits | People |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bird | 10 | 9 | 9 | 2 | 0.363 | 0.283 | 0.278 | 0.311 | 107 |
| Cat | 29 | 24 | 20 | 15 | 0.417 | 0.343 | 0.335 | 0.372 | 130 |
| Dog | 6 | 14 | 7 | 5 | 0.370 | 0.299 | 0.292 | 0.327 | 67 |
| Frog | 9 | 13 | 11 | 25 | 0.409 | 0.329 | 0.323 | 0.363 | 103 |
| Horse | 41 | 30 | 31 | 27 | 0.320 | 0.268 | 0.263 | 0.292 | 206 |
| Elephant | 27 | 17 | 15 | 5 | 0.385 | 0.306 | 0.299 | 0.336 | 138 |
| Fish | 62 | 31 | 28 | 17 | 0.332 | 0.252 | 0.250 | 0.284 | 224 |
| Giraffe | 77 | 71 | 65 | 57 | 0.328 | 0.256 | 0.251 | 0.280 | 233 |
| Rabbit | 48 | 43 | 33 | 40 | 0.394 | 0.323 | 0.318 | 0.358 | 196 |
| Butterfly | 35 | 17 | 17 | 5 | 0.436 | 0.344 | 0.341 | 0.389 | 206 |

## Why would better prediction draw worse?

This run cannot say. Two possibilities fit the numbers, and neither has been tested.

1. **Shared strokes know how lines continue, but not where they belong.** The prior ignores position. It could turn a faint but well-placed animal into smoother lines in the wrong places.
2. **The local learner may be repeating its few examples.** Its drawings became less recognizable as examples increased, 404, then 344, then 308. That is odd for a learner that is generalizing. None were exact copies, but near copies were not measured. **Update:** [147](../147-copies/report.md) measured them and found that close copying does not explain it.

A prediction score is also measured with a real person's earlier dots in view. While drawing, the model sees only its own, so mistakes build up.

## Storage

The original memory with 100 styles was packed, unpacked and compared.

| Form | Before general compression | Final file | Times smaller than the original |
|---|---:|---:|---:|
| Original counters | 7,357 MB | | 1 |
| Occupied patterns only | 351 MB | 117 MB | 63 |
| **With equal count pairs shared** | **237 MB** | **100 MB** | **73** |
| Training sketches and their styles, packed | 69 MB | | 106 |

- **Nothing changed.** All counts matched at every level, along with the scores of 10,000 test sketches in five positions and all 800 drawings.
- **Most of the saving came from dropping empty space.** Sharing equal counts took off another 33% before general compression and 14% after.
- **It is still larger than the training sketches.** This is exact storage of what was counted, not a discovery of shared parts. It is unpacked to full size for use, so it does not reduce the memory needed to run.

## Run

- Code `35b3ac43cefe31bd78ca233bfae20e26195e406f`. Python 3.12.3, NumPy 2.2.6, PyTorch 2.6.0 with CUDA 12.4, Pillow 13.0.0, RTX 4090.
- **NumPy differs from the request, which named 2.3.5.** The existing picture environment has 2.2.6, and nothing was installed. Before the run, both versions gave identical row orders, thresholds, shuffle, and a small test drawing and judging.
- All 17 tests and the smoke pass succeeded. One run, no retries.
- 2 minutes 15 seconds in total, 127 seconds for the full study. Peak memory was 1.8 GB on the computer and 10.9 GB on the graphics card. Local output was about 212 MB for the full study.
- Seeds and rows were as requested. Digests are in the [summary](summary.json).

## For the next design

1. **Measure near copies.** Compare each drawing with its own training examples and with unused sketches. This would test the second explanation above, using the same seeds.
2. **Give shared strokes a sense of place,** such as a coarse region of the page or the shape drawn so far.
3. **Score drawing directly.** Prediction improved in every animal while drawing got worse, so prediction alone should not stand in for drawing quality.

## Limits

One set of examples per animal and size, one judge and ten animals. The donor groups overlap, so the ten animals are not fully independent. The judge misses 37% of real sketches and is weak on dogs. These learners use one style per animal, so their drawings are rougher than the [100-style version](../pictures/report.md) and should not be compared with it. Nothing here shows that the model has learned parts such as ears. No correction was made for multiple comparisons.

Sketches come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset) by Google, Inc., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only generated drawings are shown. The sketches, archives and learned tables stay on the owner's machine.
