# Integer picture memory, first repair

**Math used.** [Discovery of variable blocks](../research/bqp-cancellation-geometry/sudoku/representations.md) motivates a bounded search over the measured joint distribution. [Weighted contextual equivalence](../docs/context.md) acts directly in reading, drawing and restoration through [EffectTable](effect_rows.py). No gradients, floating-point learning, GPU, original style counts, stock dot neighborhood or copied checkpoint. The older picture scores remain historical comparisons.

**What happened.** The linked model read 19 of 26 upper-case letters. Singleton coordinates also read 19 and shuffled blocks read 21. There was no demonstrated advantage from learning these blocks. Removing the rabbit domain gave 19 again. The rabbit compositions are fragmented. We have no evidence here of learning what an ear is.

![All 54 linked draws and 54 independent controls on exactly the same training pool](picture_spectrum_gallery.svg)

Each pair starts from one integer seed. The first uses the preceding learned role. The second omits that link. Paths consume randomness differently. No picks or human scores. The bottom row consists of model compositions from real training rabbits. It is not a human reference.

## How a distinction enters learning

1. Supply a 28 by 28 binary measurement grid and task/name labels. Ask which coordinate separates the largest number of ordered pairs of training images. Then compare every remaining coordinate with the most recent one. Choose the largest absolute discrepancy between the two products of the diagonal counts in the two-by-two table. Record the counts as a witness. This is a dependence heuristic. A dependency visible only in triples can be missed.
2. In that learned order, try groups of up to six bits. Recursively split anywhere the full joint histogram equals the product of its projected marginals, checking with exact integer cross products on every combination. This weighted adaptation has a bounded candidate search. It makes no universal factor discovery claim.
3. For each block spelling, compare the complete empirical response rows to both questions. One asks for the task and name. The other asks for the joint task, name and two adjacent spellings in the discovered order, including block identity. Only equality across both rows permits the same local role. Save support, examples, and a separating question when they differ. **911 histories became 896 local roles.** There were 193 roles supported by both domains. Counts of shared roles alone do not demonstrate transfer.
4. Recheck every potential merge against the task, name and **all** other bits. Full-page equality implies equality after projection, so only the 29 local candidate histories need this stronger test. **Zero full-page merges.** Local roles remain restricted to the declared local interface. The generative chain may produce combinations absent from the training bank. No claim of globally interchangeable parts.
5. Reading sums fixed-point name probabilities across supported roles within the requested domain, abstaining on ties. Drawing samples a role from the requested tag and previous role, then a supported spelling using the observed multiplicities. This uses a supplied one-step chain. No independent statistical confidence is inferred from the sums. Repair hides one entire learned group and conditions on both adjacent roles and the supplied name, abstaining on missing or tied evidence.

## Data, controls and limits

Training included A–Z rendered in four installed fonts at 22 pixels (DejaVu Sans, DejaVu Serif, Liberation Sans and Liberation Serif). Development used Open Sans only. Pillow rasterization is an external data source. The other ten images are the bottom row of the [published pairs](../results/pictures/rabbit-closest.png) extracted losslessly according to [the gallery writer](pictures_study.py). These are genuine human sketches selected for similarity to prior model outputs. Eight were used for training and two for development. They are neither random nor a new test set. A single animal label cannot test animal classification.

| Earlier question | What this repair checks |
|---|---|
| 146, transfer | Compare mixed-domain and separate training. No letter gain. Transfer to a tenth species remains open. |
| 147, copying | None of the 54 linked outputs exactly matched a same-tag training image. Rabbit maximum intersections over union with training were 4053 and 4694 per 10000. Whole-image differences do not exclude copying parts. |
| 148, influence | Save every selected source and retrain without the first training rabbit. The two rabbit drafts changed in 202 and 200 bits. This includes changes to the representation and random draw order. |
| 149, position | Shift the held-out letters one pixel right. Correct answers fell from 19 to 10. |
| 150, history | The gallery compares one previous role with independent selection. A learned slow timescale is untested. |
| 151, recognition | Preserve all draws. No human evaluation was requested or inferred. |
| 152, repair | Erase group number equal to the evaluation row index modulo group count. The letter run restored 14 exactly out of 26, abstained 10 times and missed twice. Group sizes and difficulties differ across controls. This tests a known missing location, not detection of flawed drawings. |

## Reproduce from the repository root

Use Python 3.12, NumPy 2.3.5 and Pillow 13.0.0. Each output directory must be new. The gallery requires the five font filenames specified in [the loader](picture_spectrum_run.py). Fonts and installed versions can change the results. The run writes all attempts, group assignments, contingency tables, response witnesses, overlaps, source indices and input digests to the new directory.

~~~sh
python3 binary/picture_spectrum_run.py out/picture-check --rabbits results/pictures/rabbit-closest.png --glyphs
python3 -m unittest discover -s binary -p test_picture_spectrum.py
~~~

The reference training digest is `c1c340428c0b1352c030ee5889e8c26aff85ca3940436797d44ecc46427f9178`. The development digest is `79503e85d0acda8bc65d3fa13369359eb9af6a15bd437a87b078991dbdc3d68b`. The gallery SVG digest is `c4f8507bb5f4d2115fe1b95f03fc0a5d0d8dde31aba26bc6e09f7589108546a7`. Hashes are SHA-256.

For previously authorized local training and development banks only, use the existing files. The following larger run has **not** been performed here. CIFAR Python batches use pickle, which may execute code. Use only verified trusted local copies. No downloads or test-bank access are required.

~~~sh
python3 binary/picture_spectrum_run.py out/picture-local --quickdraw QUICKDRAW_FOLDER --letters LETTERS.npz --trusted-cifar CIFAR_PYTHON_FOLDER --train 8 --dev 2
~~~

The Quick Draw adapter follows the original integer permutation, starts at 1400 for training and 1000 for development and thresholds at 100. The letter bank uses its original train and dev arrays with case-sensitive labels. Photo input uses six animal categories in batches 1 and 2, with a 28 by 28 center crop and a supplied binary brightness test. Photo classification and generation here concern monochrome structure only. Full-color generation and evaluation on separate labeled photos remain outstanding. Input conversion and scoring assumptions are supplied, not discovered. No claim of comparable performance with the older tests.

Quick, Draw! data by Google, Inc., under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), binarized by the original project and recomposed here. [Source](https://github.com/googlecreativelab/quickdraw-dataset).
