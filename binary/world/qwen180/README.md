# 180 · Test correction transfer with an FP32 vocabulary read

[179](../../../desk/179.md) exposed two separate issues. At the eight-neuron cut the largest observed forecast change dropped from 0.03121 to 0.00112 when only the final multiplication used FP32. Even with that change, the average distance for the fitted model was larger than for plain deletion. The [180 design](../../../desk/180.md) tests the two changes separately.

## What the model actually runs

The [decoder](engine.py) keeps stored weights and hidden layers in BF16. It casts the normalized state and one block of 2,048 vocabulary rows to FP32 **before** multiplication with reduced precision disabled. For a 5,120-wide model a full converted weight tile takes 40 MiB. This is the readout used for sampling, every full curve point, evaluation, export verification, greedy generation and [local inference](local.py).

The [gate](gate.py) compares full distributions using total variation (TV) in FP64. It recomputes the original 16 right-padding comparisons in FP32 readout mode. At each site the larger of the following two values is the radius.

- Maximum TV across the original layout variations relative to the unpadded original.
- Maximum TV from moving one of the eight highest original logits by one adjacent finite **FP32** value in either direction.

Any winning token absent from all original executions at that site still vetoes. No radius uses the candidate. Lowering the final readout error can also lower the radius. Passing requires measurement.

The short comparison records the BF16 control on **the same normalized states** for every method, using the original 179 BF16 rule as well. It measures how much the unedited forecast changes from switching precision alone. It also reports the deployed candidate directly against the historical BF16 original. The full run retains that direct comparison on held-out data and a separate BF16 greedy control. Preservation claims for 180 are relative to the FP32-read original.

## How to distinguish a repair from a deletion

The original donor ranking uses only the first half of the familiar inputs and stays common across methods. [Fixed auxiliary inputs](contexts.py) are independent public text written for this run. No network or extra data source is required.

| Role | Input | How it affects the model |
|---|---|---|
| Discovery | First eight familiar starts | Rank the donors and fit the read |
| Additional fit | 32 new starts | Add 256 activation rows before selecting partners and fitting |
| Screen | 16 other starts, four groups of four | Choose the transfer scale or reject the correction |
| Confirmation | Other eight familiar starts | Report transfer and allow end-to-end vetoes, with no fitting |
| Fresh quick test | 16 more starts | Report performance on frozen quick edits only |
| Final held test | Disjoint original held starts, two sampled continuations each | Score only after the full curve is sealed |

The quick comparison uses the original 96 sites and 96 fresh sites. First two token prefixes are checked for overlap across the quick roles. The full run uses 368 original activation rows per half and 512 forecast sites in each split. The additional fit rows raise discovery support to 624 rows per layer in the full run. The screen rows have no role in choosing donors, partners or regression coefficients.

For each cut, use the [179 fitter](../qwen179/fit.py) on augmented discovery rows. Search all actual survivors for signed proportionality first. Use the shared-context walk W and reduction in squared residual for approximate directions. Increase unit-normalized ridge from 0.01 to 0.25 with at most 64 regression columns. Exact transfers can use additional surviving columns. An observed match can still fail on other histories.

On the screen rows let T be the read lost to deletion and C the contribution of the proposed correction. The minimizer of the squared error ‖T − a C‖² with 0 ≤ a ≤ 1 is

$$
a_* = \operatorname{clip}_{[0,1]}\frac{\langle T,C\rangle_F}{\langle C,C\rangle_F}.
$$

Use zero if C vanishes. The actual writes are discrete. [Screening](repair.py) compares the original surviving read with writes at 1, a* and a*/2, casting each proposal into its actual storage type before evaluating it. The error is the squared norm of the difference between T and the read recovered by the **stored change**. Select the lowest total error that improves on plain deletion and does no worse in any of the four screen groups. Break ties toward the smaller scale. If none qualifies, store no correction for that layer and cut. Its result is deletion. Report how often that happens and how much survives conversion.

This bounds the observed group errors for the local linear read. It does not guarantee better forecast probabilities or generalization to new inputs. Separate reporting on confirmation, new quick inputs and final held inputs tests those claims. A repair win requires a real write, zero vetoes and both lower mean TV and lower mean KL than deletion at the same size and layout. No credit for a tie or an unchanged read.

## Quick measurement and full decision

The [quick check](quick.py) freezes all edits before scoring new inputs. It verifies that the cached unedited final layer reproduces both readouts exactly. At 1, 8, 128 and 1,024 final-layer removals it compares deletion, 179 and 180. At 1,024 and 24,064 removals **per layer across all 64 layers** it streams the entire edited network for both deletion and 180. Both physical and temporarily padded executions are tested. The 64 paired rows are diagnostics. The smallest tensor payload is 18,212,497,408 bytes before overhead. No model is admitted or claimed resident from a quick comparison.

Only a separately approved [full invocation](job.py) may search the 32-point schedule. Its [decision loop](curve.py) evaluates the physical slice first. If it fails or has any discovery TV drift, also test the same stored tensors with transient zeros restoring original arithmetic width. Prefer a passing padded layout if it rescues a rejection. When both pass, spend mapping bytes only if the padded version saves net bytes and reduces discovery maximum TV without increasing discovery mean TV, mean KL or top-1 changes. A synthetic duplicate demonstrated that a marginal compact pass can have held-out conflicts even when padding restores exact equality. This choice uses discovery statistics and calibration vetoes, never held-out outcomes.

The first failure of both layouts ends admission. Record counterexamples privately, replay prior admissions in their selected layouts and revoke the first broken version and its descendants. The remainder of the curve and independent probes cannot change the seal. No reselection after held-out evaluation. Positive net saving and zero held vetoes are necessary for preservation in this tested scope. An actual resident reload, identical reloaded forecasts and nonempty generation matching all eight FP32-original tokens are also necessary for a fit claim.

The [guard](guard.py) includes the completed 179 check in the active clock. It counts the 177 source, checked 179 directory and all 180 data against one disk quota. Only a matching successful 180 quick check can lead to a full start. An intentional pause of the full phase is the only continuable state. Keep all sampled text, state, masks, positions and weights local.
