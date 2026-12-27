# Native picture controls for the new memory

**Status.** [The driver](picture_spectrum_native.py) uses the [integer picture representation](PICTURE-SPECTRUM.md) and the common [effect tables](effect_rows.py). No scores from the old picture systems apply. The six component checks passed locally, including an end-to-end exercise with installed A, B and C glyphs. The owner's Quick Draw, letter archive and CIFAR batches were unavailable here. Their outcomes remain unknown.

**Copying warning.** In the three-letter integration check, with just two training examples per letter, all six joint slow outputs exactly matched same-class training glyphs. The joint fast control copied two of six. The reader named all twelve correctly. A good reader score alone is insufficient. The report also counts correct answers excluding exact copies. Near copies remain possible.

## Reproduce locally on existing development data

From the repository root, choose new output directories. Inputs stay local. No requests, downloads, paid services, human scoring or test-bank access are part of this driver. Use Python 3.12, NumPy and Pillow. The test uses installed font families and skips if unavailable. The trusted CIFAR option reads Python pickles which can execute code. Use only a verified local copy of the original archive.

~~~sh
python3 -m unittest discover -s binary -p test_picture_spectrum_native.py
python3 binary/picture_spectrum_native.py out/sketch-native --quickdraw QUICKDRAW_FOLDER --train 8 --dev 8 --attempts 8
python3 binary/picture_spectrum_native.py out/letter-native --letters LETTERS.npz --train 8 --dev 8 --attempts 8
python3 binary/picture_spectrum_native.py out/photo-native --trusted-cifar CIFAR_PYTHON_FOLDER --train 8 --dev 8 --attempts 8
~~~

## Which questions the run answers

**Transfer and recognition, 146 and 151.** Each target animal keeps eight examples throughout. Compare a representation fit on all ten species, another fit only on the target, and a third fit after cyclically reassigning donor pixels across examples within each species. This last control preserves each position's frequency but perturbs the joint patterns. The learner receives no prescribed neighborhood. Donor evidence can affect discovered coordinate order, factor boundaries and role labels. Emission rows are fit on target examples alone. This tests access to the nine other classes during representation discovery. It does not test a frozen nine-class network or independently discovered semantics. The letter command repeats the comparison over upper- and lower-case labels.

A second reader uses the same mathematics with disjoint training rows. Record its answers on both human references and every generated attempt. No recognition claim should rely on this related reader alone. Check copied attempts and the donor-scrambled control before interpreting a difference. This is a development comparison with no statistical pass threshold.

**Copying, position and influence, 147–149.** Save the maximum intersection over union against the target training bank and against development examples, in units of 1/10000. Use equal bank sizes to interpret the maxima. Record exact copies, correct answers after excluding them, and classification before and after shifting held-out images right one pixel with blank fill. Refit the consequence rows after omitting each target example, one at a time. The representation stays frozen in that ablation, so the example can still have influenced its discovery.

**Using earlier information, 150.** In the learned ordering, the fast model sees the previous role. The slow version additionally finds an earlier role which separates as many conflicting continuations as possible among examples that share the previous role. A saved witness gives block, earlier index, two training row numbers and number of separated pairs. With no witness, only the previous role is used. Store both current and joint current/next spelling distributions. Share responses only when both distributions agree exactly, preserving support. Unseen keys fall back to shorter contexts and finally to the measured target marginal. This is sequential image memory, not a demonstration of physical time scales or an exact whole-page equivalence theorem.

**Repair, 152.** Erase a predetermined 7 by 7 region of each development picture, using identical locations in every arm. Supply the mask and label. Clamp every visible bit. For a block intersecting the mask, recover the most frequent compatible measured spelling, breaking ties by smaller code. With no supported choice, fill hidden bits with zero and report unsupported bits separately. Count wrong bits before and after, and exact restorations. This measures completion at a known location. Autonomous defect detection in a generated drawing remains untested.

## Data separation and artifacts

- Quick Draw uses the original per-species permutation. With the default budget, rows 1400–1407 train the generator, 1408–1415 train the reader and 1000–1007 supply development references. These are row positions in the permuted archive. The letter command uses distinct rows from train and dev in the existing prepared file. Related training glyphs or identical pictures can occur in different rows.
- A report records training, reader and development SHA-256 digests, output order, recovery measures and individual source omissions. Each class archive retains all six arms, corresponding repairs, masks and leave-one-out attempts. PNG sheets keep every generated draft, ordered by class then seed. No selection of best drawings. Seeded integer sampling uses rejection. Sensor conversion and data preparation are external to the learner.
- The photo command uses six animal classes in prior CIFAR training batches 1 and 2. It preserves all 32 by 32 RGB samples as 24 bitplanes, sharing one discovered partition across the planes. A supplied plurality of per-plane class predictions selects the label or abstains on ties. The gallery combines per-plane conditional drafts using a common seed and retains all pixels in lossless RGB. The cross-channel coupling from that seed is supplied. It does not establish a learned joint color law. Photo classification, exact-copy flags and generated images are saved, without the six sketch ablations.

Quick Draw is by Google, Inc. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The adapter binarizes the images. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) is by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.
