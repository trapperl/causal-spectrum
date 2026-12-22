# Can a new observation resolve an old question without an ID?

**The JEPA matcher put the correct memory first on all 45 genuine returns. It accepted 35 of them, left 10 open and rejected all 180 decoys.** A simpler control that applied the same mathematics to changes in the pixels accepted 43. Both used the same frozen JEPA to decide how many groups the incoming data supported.

[Protocol](ASSOC_PROTOCOL.md) · [Scores](results/association.json) · [Original decisions](results/association-queue.json) · [New scenes](results/association-mixed.json) · [Location tests](results/association-shift.json) · [Reproduce](#reproduce)

![The correct memory often ranked first even when its score was below the cutoff. In the fresh eight-group test, 18 of 20 ranked first and none cleared the cutoff.](results/associative-recall.png)

## What the system remembered

We started from the [225 cases left open](MEMORY.md) before the previous revisit experiment. The earlier database kept spectral summaries but lacked the directions needed for matching. We rebuilt one search key per sensor from each case's last **actually observed** prefix. This reconstruction used the old synthetic events once. During retrieval, the system had only compact keys and the new panel.

Each incoming observation was a batch of **512 new events**. We drew new phases, textures, layouts and independent Gaussian noise of standard deviation 0.10. A returning source shared its underlying two visual directions and response law with a stored case. The new data had no case ID, sensor tag or correspondence between individual events and old rows. We shuffled the keys and queries independently. Each of five previously trained encoders searched its own bank of 44–47 records because their feature coordinates differ.

All 45 recoverable cases involved eight groups. Each had a continuous counterpart with the same visual directions, making recognition of location or visual style insufficient. The other 180 records in the queue had no discrete answer. The 45 genuine returns come from 37 underlying matched scenes. The observations are correlated within scenes and encoders.

The [persistent replay](assoc_experiment.py) journaled the first accepted association in a new SQLite copy. **35 records closed correctly, none closed incorrectly and 190 stayed open.** The original database remained intact. Internal addresses let the system update a record after it chooses one. They supply no hint to the similarity calculation.

## Retrieval and the decision to commit

The existing [spectral estimator](COUNTS.md) first inferred the incoming group count and applied its [0.4300 evidence threshold](STOPPING.md). Every genuine return passed. A separate association threshold determined whether the new observation should change an old record. First choice measures whether the correct record ranked highest before thresholding. A wrong link includes giving the right count to the wrong record.

| Matching rule | Right first choice / 45 | Correct links | Wrong links on returns | Withheld | False links / 180 decoys |
|---|---:|---:|---:|---:|---:|
| Mean feature cosine | 5 | 1 | 0 | 44 | 6 |
| Angular magnitude alone | 5 | 0 | 0 | 45 | 0 |
| Principal plane alone | 21 | 12 | 11 | 22 | 56 |
| Plane and angular magnitude | 44 | 29 | 0 | 16 | 0 |
| **Plane and aligned angular phase** | **45** | **35** | **0** | **10** | **0** |
| Pixel changes, plane and aligned phase | 45 | 43 | 0 | 2 | 0 |

The basic plane comparison confused many cases with similar visual structure. Combining plane similarity and the angular pattern eliminated those observed false links on this queue. The pixel control shows that the learned representation did not give the best retrieval here. The simulation provides clean reference frames and a highly structured visual change.

### Which decoys did the primary rule reject?

| Incoming pattern | Passed the count test | Attached to a memory |
|---|---:|---:|
| New visual directions, same eight groups | 45/45 | 0/45 |
| Original directions, different count | 45/45 | 0/45 |
| Eight groups on a previously smooth-only sensor | 45/45 | 0/45 |
| Smooth variation on the original directions | 0/45 | 0/45 |

The association check therefore rejected 135 decoys for which the incoming count itself looked convincing. The original count test filtered the remaining 45. These observed zeros do not establish a zero error rate outside this benchmark.

## What the math does

We use the first two principal directions in the **feature** coordinates of the frozen JEPA's 896-dimensional hidden changes. This permits comparisons between batches whose rows do not correspond. The old and new planes have orthonormal bases $U$ and $V$. Their similarity is

$$
P=\tfrac12\lVert V^\top U\rVert_F^2.
$$

Each key also stores complex angular moments $c_m=n^{-1}\sum_j\exp(\mathrm{i}m\theta_j)$ at orders 3–16. We use unwhitened projected coordinates and retain the phase. The [alignment code](assoc_features.py) uses the orthogonal polar factor of $V^\top U$ to account for arbitrary basis rotations and reflections. For the count $m$ proposed by the incoming data, the [matcher](assoc_match.py) calculates

$$
S=P\,\operatorname{Re}\left(c_m^{\rm old}\overline{\widetilde c_m^{\rm new}}\right).
$$

The tilde indicates the aligned moment. Each record gets the higher of its two sensor scores. A tie between records leaves the question open. The coordinates of the visual response must be comparable. Aligning two PCA bases corrects an arbitrary coordinate convention, while a physical change to the response angles can still alter the score.

**What was learned.** The encoder, scoring formula and count gate stayed fixed. Each method's association cutoff was fitted on separate simulated five- and seven-group examples with known same-source and different-source pairs. Calibration used 80 genuine returns and 240 decoys. The objective awarded one point per correct link and deducted two per false link, favoring the higher cutoff at ties. The resulting primary cutoff was 0.16088. The source pairing is supervision during calibration. Test pairs and true counts were available only for evaluation.

## Does it generalize to other counts?

The fresh test used different sources, one previous noisy reading per key at noise 0.45, and a new panel at 0.10. Each bank had 48 single-sensor records with smooth counterparts and unrelated smooth-only sources. This diagnostic includes sources regardless of whether the original controller would have deferred them.

| Groups | Right first choice / 20 | JEPA links / 20 | Pixel links / 20 |
|---|---:|---:|---:|
| 3 | 20 | 20 | 20 |
| 4 | 20 | 20 | 20 |
| 6 | 20 | 17 | 20 |
| 8 | 18 | 0 | 13 |
| **Total** | **78/80** | **57/80** | **73/80** |

Neither method made an incorrect assignment on the 80 returns. The JEPA matcher accepted none of the 240 decoys. The pixel matcher accepted two. The most important failure was at eight groups. **The correct memory ranked first 18 times, but every score fell below the cutoff.** The highest eight-group score was 0.112. A decoy reached 0.116. Lowering one global threshold cannot rescue all those cases while keeping every decoy out.

The prior queue had a different distribution of noise and repeated observations. The comparison does not isolate a cause for that difference. A useful follow-up would estimate uncertainty in each stored moment and calibrate it on new sources with varying noise and counts.

## What changes when a pattern moves or rotates?

Two separate stress tests reused the intended old records but changed the rendering. Moving the patch to the next quadrant or physically rotating the eight centers by 11.25 degrees reduced accepted phase-based links to **0/45** in each test. Keeping only angular magnitude with plane similarity preserved 28/45 under rotation, at the cost of lower recovery on unrotated returns.

### Follow-up after observing the location failure

We added an [exploratory location search](assoc_shift.py) without rereading old images. A least-squares map through the frozen first-layer weights approximately projects the two stored directions into image coordinates. It omits the nonlinear activation. We orthonormalize these directions, compare the four possible quadrant translations and take the best agreement. Cutoffs for this extension came from the original calibration sources only.

| Location test | Original JEPA rule | JEPA directions with shift search | Pixel directions with shift search |
|---|---:|---:|---:|
| Original records with moved patches | 0/45 | 34/45 | 43/45 |
| Fresh moved returns | 0/80 | 55/80 | 68/80 |
| False links on 80 fresh wrong-count decoys | 0 | 0 | 1 |

The [fresh location test](assoc_transfer.py) used another 80 sources with 3, 4, 6 and 8 groups. The destination differed from the original location and was hidden from the matcher. Shift search on JEPA directions put the right memory first in 79/80 cases. Its 55 accepted answers were correct. All 20 fresh eight-group examples were withheld. This search only covers the four quadrant positions in the simulator.

The [motion follow-up](MOTION.md) replaces the fixed search with learned transformations and tests how predictions change after conflicting evidence.

## What this establishes

The experiment demonstrates content-based lookup and selective updates from new batches of events in a controlled setting. The system needs an encoder-specific memory bank, a clean reference for each event, a response pattern that persists and enough samples to estimate its geometry. It has not demonstrated recognition of single unrelated observations, natural images or semantic connections between different domains.

## Reproduce

The standalone package includes all five frozen teachers, the inputs needed to reconstruct the earlier queue, the search keys and query panels in compressed feature form, separate scoring keys, and the completed journal. Use Python 3.12 on CPU. Run from the extracted folder.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t .
python -m jepa.assoc_verify
~~~

To run again in a fresh folder, use the following commands. From a repository checkout, first generate the [prior memory inputs](MEMORY.md#reproduce) through the memory training step. The saved journal refuses overwrites.

~~~sh
python -m jepa.assoc_world --workers 3 --out runs/repeat
python -m jepa.assoc_experiment --out runs/repeat
python -m jepa.assoc_transfer --workers 3 --out runs/repeat
python -m jepa.assoc_shift --out runs/repeat
python -m jepa.assoc_verify --out runs/repeat
~~~

Install Matplotlib and run `python -m jepa.assoc_plot` to regenerate the figure from the archived run. Floating-point differences across platforms can affect nearly tied scores.
