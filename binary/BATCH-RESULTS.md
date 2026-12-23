# Causal Spectrum · Math and embodiment results, 027–034

[Design and math review](BATCHES.md) · [Family proof and arm transfer](FAMILY.md) · [Offline viewer](batch-lab.html) · [Runner](batch_run.py)

**The strongest result connects both batches.** A search over certified examples recovered one formula for a family of motions. It matched all 399 unseen certified maps and admits an exact proof. Applied to a simulated joint, the formula reveals a correction for the order in which the simulator updates velocity and angle. The correction becomes less accurate on large swings. This follow-up used the known form of the motion equations and is exploratory.

For control, the best starting point is to **fit the physics of this arm, test stored knowledge against fresh motion, and pay for a new measurement only when it is worth the cost**. A neural correction helped on one precision test and lost accuracy on loads outside the training range.

## Math batch

| Study | Main result | What the comparison tells us |
|---|---|---|
| [027 · Composition](../results/027-composition/report.md) | The sparse rule transferred to new component pairs in **98.19%** of systems and recovered the exact terms in **90.48%**. | Weighted addition transferred in 18.36%, a dense fit in 93.02%. The learner kept 94.63% of additive controls simple. The candidate vocabulary included the true couplings. |
| [029 · Conserved quantities](../results/029-invariants/report.md) | The learner found a numerical invariant in **96.78%** of systems and rejected all 2,048 damped twins. | Always fitting the full quadratic achieved 96.39%. The stronger reason to select a simpler form is compactness. All methods rejected the twins. |
| [030 · Proof](../results/030-identity-check/report.md) | **2,037 of 2,048** proposed quadratics passed exact substitution. A search with 16 proposals certified 1,158, compared with 128 proposals in the full search. | The checker rejected all 2,048 altered maps and all 2,048 altered formulas. Testing at a fixed numerical tolerance caught only 11 of each. The perturbations were deliberately smaller than the tolerance. |

The learner in 030 used noisy training paths and clean selection paths. Only the proof checker received the exact rational motion map. Repeated maps occur in these counts. The subsequent [family search](lift_invariants.py) used the rational map entries as inputs and the certified quadratics as examples. It fitted 728 distinct maps, then recovered the coefficients on all 399 remaining distinct certified maps. We also verified the polynomial identity on an exact interpolation grid and derived a geometric proof.

**A practical use for the formula.** On 512 fresh simulated arms, a small unforced swing with no friction produced a median maximum deviation of 4.96% in the ordinary small-angle quadratic over five seconds. The recovered quantity varied by 0.084% with known coefficients and 0.296% with an estimate from a noisy probe. At a large angle the deviation reached 6.60% with known coefficients. Under friction the constant rule failed. A separate derivation predicts decay for a linear arm. [Derivation, controls and limits](FAMILY.md)

## Embodiment batch

These are simulated single-joint tasks. We supplied the controller with the form of the equations, a torque interface and noisy angle and speed readings. It estimated coefficients. For 028, 032 and 033 a stop requires final angular error at most 0.04 radian and speed at most 0.35 rad/s. Each planner picks among the same 625 torque sequences.

| Study | Main result | Decision |
|---|---|---|
| [028 · Fit and control](../results/028-joint-dynamics/report.md) | After 0.64 s of probing, the fitted planner reached **95.61%** of goals. Nominal physics reached 33.64%, omitting drag reached 62.94%, and the true-parameter planner reached 95.65%. | Keep drag in the fit. Performance is already close to the true-parameter result under this action menu. |
| [031 · JEPA](../results/031-arm-jepa/report.md) | On unfamiliar loads, a spectral JEPA scored **86.28%** within 0.025 radian. Learning the error of a physics prediction raised accuracy to **97.61%**. Direct physics scored **100%**. | Physics helped the host. The comparison with direct physics went against a general neural advantage. See the split below. |
| [032 · Motor memory](../results/032-joint-memory/report.md) | Checking memory against a brief trial improved stops on returning arms from **79.00% to 92.19%**. On changed arms it lost 6 otherwise successful goals per 1,024, versus 364 with forced recall. | Reuse a memory only after checking it. On changed arms the gate still lost 0.59 percentage points against a fresh fit. |
| [033 · Probe cost](../results/033-probe-budget/report.md) | Selective probing reached **93.75%** of goals using extra probes on 50.98% of trials. Always probing reached 94.14%. Random selection with the same budget reached 90.09%. | Selection worked. At the specified price of 0.20 successes per probe, never probing again had higher utility. |
| [034 · Revealing pushes](../results/034-directional-probes/report.md) | Given two known candidates, the targeted push identified the right one **95.51%** of the time, versus 82.86% for a random push and 48.88% blind. | Maximizing average sensitivity also reached 95.51%. Maximizing total movement reached 95.12%. There is no clear gain from targeting the specific direction here. |

### When does the neural correction help?

The two 1,009,088-parameter JEPAs in each block started from the same weights. Each trained for 24 minibatches on 256 arms, then a readout learned to predict the final angle for each of four torque plans. This tests a frozen host plus a small readout. The controller in 028 solves a different task.

| Test | Direct physics | JEPA correcting physics | Difference in percentage points ± one paired SE |
|---|---:|---:|---:|
| All loads, within 0.005 rad | 78.70% | 84.99% | +6.29 ± 0.85 |
| Unfamiliar loads, within 0.005 rad | 78.20% | 71.68% | −6.52 ± 1.48 |
| Unfamiliar loads, within 0.025 rad | 100.00% | 97.61% | −2.39 ± 0.47 |

Spectral alignment improved the last test by 2.93 ± 0.61 points over plain JEPA. Simply adding the physics prediction as a feature gained only 0.12 ± 0.09 points over adding another arm's forecast. That control leaves the value of simple attachment unresolved.

### Which measurements are worth buying?

For a cost $c$ measured in successful stops, compare goal rate minus $c$ times extra-probe rate. At the observed means, the adaptive policy leads the tested policies between approximately **0.008 and 0.158**. Below that range always probing wins. Above it skipping the extra probe wins. These are post-run break-even estimates from the same data with no uncertainty interval. The viewer lets you vary the cost. Hardware experiments would also have to price time, energy and wear.

## Where to use the project's math next

The [source-by-source review](BATCHES.md) maps each idea to a test and a control.

1. **Test motion consistency before recalling a law.** Combine 026's memory check with the decay relationship derived from 030. Compare fresh fitting, the existing gate, a gate using deviation from the decay law, and both together. Hold out unfamiliar payloads and drag, match the observation budget, and count successful stops and harmful recalls. The current experiment measured drift only.
2. **Learn when to use the JEPA correction.** Use a separate calibration set to decide between direct physics and a residual prediction. Keep unfamiliar loads blind. Report the 0.005 and 0.025 radian outcomes separately, with the uncorrected model as a required control.
3. **Give directional probes a stronger test.** R102 and R136 motivate finding actions that separate identical observations. The R178 midpoint bound explains the cost of a blind forecast. R185 motivates the comparison of sensitivities. The rankings reversed in 46.09% of cases in 034, but that did not improve identification over average sensitivity. A two-joint setup with competing directions and a fixed motion budget would test whether the distinction matters.

## Audit and replay

- [Pinned code](https://github.com/trapperl/causal-spectrum/commit/a72a3a4a6eeab89e770906f501736038e8255194) · [Batch requests](https://github.com/trapperl/causal-spectrum/commit/c0f229521ff757e41ed3c11ad088951dcbfcae41) · [Returned reports](https://github.com/trapperl/causal-spectrum/commit/59664f2611d2740d1677773dff3abe07f4436b07)
- Each study used 16 independent blocks of 128 tasks, for 16,384 primary tasks plus controls. The block is the statistical unit. The design requires a gain greater than two paired standard errors. These are exploratory comparisons without a multiplicity adjustment.
- On the RTX 4090 host, fitting and simulation ran on CPU and integer ranking used CUDA. Summed elapsed time from each smoke start was **39.21 s**. The 128 timed blocks accounted for **13.34 s** including simulation, scoring and fixtures. Peak reported host memory was 834.3 MiB and maximum reserved CUDA memory was 24 MiB. These timings exclude development, queue delays, the separate replay and follow-up work.
- The shared run passed 41 tests including CUDA. All 234,672 CPU and GPU smoke comparisons agreed. Independent CPU replay matched all 4,928 score counts and 277 paired summaries. The largest difference in the exported example models was $9.37\times10^{-8}$ or less, in 031. The allowed tolerance was $10^{-5}$.
- Rebuilding [the viewer](batch-lab.html) from all 128 blocks gave identical bytes. It displays the first 16 worlds of the first block for each of 028, 032 and 033, with all eight studies' aggregate scores. The trajectories are recorded. The invariant and probe-cost controls calculate on demand.

From the repository root, choose an unused output path. The local suite includes Node-based interaction checks. CUDA testing requires a compatible PyTorch installation and GPU.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python binary/record_batch.py --all --out runs/verified-batches.html
cmp runs/verified-batches.html binary/batch-lab.html
python -m unittest discover -s binary -p 'test_*batch*.py' -v
python -m unittest discover -s binary -p 'test_lift_invariants.py' -v
python -m unittest discover -s binary -p 'test_crosscheck_arm.py' -v
~~~
