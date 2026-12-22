# Can bits track a changing motion?

A small local pilot for Causal Spectrum. Python 3.12 with NumPy 2.3.5 suffices. No network or GPU is needed after installing NumPy. From the extracted folder run

```sh
python -m pip install numpy==2.3.5
python bitmotion.py
python -m unittest -v test_bits.py
```

The tests include a full repeat against results.json. The comparison file baseline.json contains the earlier floating-point pixel and frozen JEPA results for the same recent-evidence rule, extracted from the [original motion study](https://github.com/trapperl/causal-spectrum/blob/038f86b0df899975857531496e8cd82d5bdf9935/jepa/results/motion-update.json). The pilot runs independently of that code. I checked the regenerated training and test pixel arrays against that implementation on all five seeds.

## How it works

The input is a change from a clean reference. One bit asks if the change exceeds 0.25. The second version also asks if the change is below −0.25. These observations form two binary masks, with three possible answers per location. The simulator and sensor use floating point. Learning, composing, scoring, calibration and online updates use Boolean arrays and integers. The code uses integer indices and counters and packs bits for comparisons. It makes no claim of one-bit storage throughout or a hardware speedup.

Following the [context equivalence idea](https://github.com/trapperl/causal-spectrum/blob/038f86b0df899975857531496e8cd82d5bdf9935/docs/context.md), the context signature of a location is the sequence of binary answers across paired examples. Only unique exact matching signatures within a batch can define a permutation. The learner assumes positions are permuted. It receives 24 batches of 384 clean, aligned pairs per seed, with one unnamed motion shared within each batch. It drops locations that never activate. It retains maps repeated in at least two batches and composes them starting from identity, with a cap at 64. The cap bounds this demonstration. The number of possible permutations in general can be enormous.

Both variants found 64 active positions, four recurring maps and 16 distinct products including identity in all five runs. Every product matched a distinct programmed motion. Shuffling the outcome rows within clean batches produced zero replicated maps. This is exact matching on a favorable synthetic task. With noisy training pairs, distinct signatures can disagree even when a real correspondence exists.

The integer score counts overlapping bits, subtracts opposite signs for the two-mask version, doubles the difference and divides by total activity in thousandths. It averages six initial scores, predicts the next motion, observes the actual outcome, then averages the old score and newest score with integer division. A minimum score and minimum advantage over the runner-up allow withholding. The system can learn a motion and update its prediction without learned floating-point weights. The updating formula itself is specified by hand.

## Reading the results

Each list in results.json gives counts across 320 streams for predictions made after 0 through 5 new outcomes. For example, index 2 is the third forecast after a switch. The same streams are reused across rules and noise conditions. The table below gives correct / wrong / withheld after two observations of a lasting change.

| Input and rule | Noise 0.10 | Noise 0.25 |
|---|---:|---:|
| One bit, fixed cutoffs | 309 / 0 / 11 | 52 / 4 / 264 |
| Two masks, fixed cutoffs | 319 / 0 / 1 | 2 / 0 / 318 |
| Two masks, unique top choice | 320 / 0 / 0 | 273 / 47 / 0 |
| Two masks, calibrated cutoffs | 319 / 0 / 1 | 121 / 1 / 198 |
| Prior floating-point pixels | 319 / 0 / 1 | 236 / 0 / 84 |
| Prior frozen JEPA features | 317 / 0 / 3 | 139 / 0 / 181 |

The fixed version borrows thresholds 350 and 100 out of 1000 from the earlier cosine rule. Scores here have a different distribution. The top-choice diagnostic only rejects tied winners. After seeing the fixed results, I added exploratory calibration on five separate labeled simulations, pooling both noise levels and both lasting switches and unknown motions at index 2. The grid maximizes correct minus twice wrong, breaking ties toward stricter cutoffs. It chose 520 and 150 for one bit, 230 and 100 for two masks. The two-mask calibration increased wrong claims on unfamiliar one-pixel shifts from 13 to 67 of 320 at noise 0.10. At 0.25 it increased them from zero to one. Calibration is a tradeoff, and any new decision rule should be tested on fresh seeds. The earlier model and this pilot use different learners and scores, so this comparison does not isolate numerical precision.
