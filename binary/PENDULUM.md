# 045–053 · How much physics can a pendulum controller learn?

[Previous result](TRIO-RESULTS.md) · [Adaptation](PEND-ADAPT.md) · [Swing-up](PEND-SWING.md) · [Discovery and transfer](PEND-DISCOVER.md) · [Gravity test](#052--can-it-infer-gravity)

In 044 a controller with a supplied dynamics model learned three physical parameters. After a load change, a fixed nominal model often beat the old fit. These nine experiments separate four skills that can look similar in a successful demonstration.

| Question | What the learner gets | What would count as progress |
|---|---|---|
| 045–047 · Can it revise a model during balance? | A supplied mechanical family, a noisy calibration and streaming evidence. A separate alarm has only observed transitions. | Detect an unannounced swap, reject shoves as evidence of a new payload, and improve stopping without losing previously good trials. |
| 048–050 · Can it move from hanging to upright and stay there? | One reference path computed with supplied mechanics. A library of observed local responses is available to one policy. | Launch under its own torque, enter the balance region at the handoff, capture and hold. No upright reset. |
| 051 · Can it find the nonlinear equation? | A dictionary of candidate functions, independent calibration pairs and selection pairs. | Recover the actual terms and predict held-out configurations, including separate effects of torque, gravity and velocity. |
| 052 · Can it control without the equations? | A local linear model class, measured states and commands, reset access and the same planning objective. | Learn all entries of the transition matrix and stabilize the nonlinear pendulum. Recover information about gravity in a separate blind test. |
| 053 · Can it transfer? | A fitted source matrix and a small number of observations on a new pendulum. | Improve on both zero-shot use of the old matrix and using the new observations alone. Check longer and shorter links separately. |

The simulator knows the ground truth. The experimental policies have different access to it, described in the individual protocols. The studies use distinct draws and separately fitted predictors. Success in one does not mean a single autonomous agent learned the entire sequence. All tests are simulated, with a motor at the shoulder and a passive elbow. The planners, objectives, state coordinates and observation protocol are supplied.

## 052 · Can it infer gravity?

[Implementation](pend_gravity.py) · [Checks](test_pend_gravity.py)

A separate paired panel uses the **same equation-free transition fit** as the balance test. Change only the simulator's gravitational acceleration. Do not give the predictor a gravity label. Its inputs are noisy $q,r,v,w$ observations at five times and four scalar torque commands for each reset. Fit a $4\times5$ matrix from the 256 resets, using no structural constraint on any output row. Each reset starts close to upright. This is a local model.

For each of 128 bodies per block, independently observe two environments. The first has $g$ uniform on [6, 11] m/s². For the second, randomly assign half the bodies to [3, 5] and half to [12, 14], uniform within each. Trials use independent reset positions, commands and sensor noise. The same body is retained across both environments. Record the following readouts separately.

1. **Relative change with no gravity labels.** Take the Frobenius norm of the fitted two-by-two block $H$ from angles to next angular rates. Divide the norm in the second environment by the norm in the first. The choice of statistic and the correspondence between the two bodies are supplied. For an exact linearization with everything else fixed, $H$ is proportional to $g$. This diagnostic estimates a ratio. It gives no absolute unit scale.
2. **Calibrated absolute prediction.** Generate 128 additional training bodies per block with known accelerations in [6, 11]. Use the fitted matrix as 20 features. Center each feature, scale by its standard deviation floored at 0.0001 and fit ridge regression with unit penalty and a free intercept. Freeze the readout before testing. This version has gravity labels on separate bodies and no geometry formula.
3. **Mechanical absolute prediction.** Supply the sensor convention, link lengths and rod masses. Use the formula below on the fitted matrix. No gravity labels are used.
4. **Controls.** Compare absolute predictions with the fixed value 9.81 and a random reassignment of the mechanical estimates across systems. For ratios compare the direct response statistic with ratios of both readouts and the constant one. Singular divisions return zero and count as misses for positive targets.

### What the mechanical readout assumes

For the exact local step, let $b$ denote the two rate outputs' torque column and $H_q,H_r$ their two angle columns. The inverse inertia is symmetric. Write $G_1=g L_1(m_1/2+m_2+p)$ and $G_2=g L_2(m_2/2+p)$ for the two restoring torque slopes in the upright convention. The two angle columns subtract to $bG_1$. The first entry of $H_r$ equals $(b_1+b_2)G_2$. The step duration appears in both $H$ and $b$ and cancels. Thus for the supplied model,

$$
G_1=\frac{b^T(H_q-H_r)}{b^Tb},\qquad
G_2=\frac{(H_r)_1}{b_1+b_2},\qquad
g=\frac{G_1/L_1-G_2/L_2}{(m_1+m_2)/2}.
$$

The unknown point payload $p$ disappears. Use $L_1=0.4$, $L_2=0.3$ m and $m_1=1$, $m_2=0.65$ kg. This algebra is our interpretation of the estimated matrix. The learner is never scored for having derived the formula. The measured motion includes nonlinear departures from the local model, estimation error and sensor noise.

### Decision rules

Measure relative error at most 10% for reference, shifted, light-gravity and heavy-gravity cases. For absolute extrapolation require at least 80% on the shifted panel and gains above two paired standard errors over both fixed and permuted controls. Evaluate the calibrated readout against those same controls separately using the block scores. For label-free ratios require at least 80% success and a gain over the constant ratio. Report tighter 2% thresholds on both shifted values and ratios, and the 10% shifted score using just the first 16 resets, including a separately calibrated short readout. These are secondary tests added after development exposed ceiling effects. Each main fraction uses 128 held-out pairs per block, with 64 for each shifted subgroup. These paired worlds are separate from the 052 balancing trial.

## Cost and verification

[Suite](pend_experiment.py) · [Runner](study_runner.py) · [Review](study_review.py) · [CPU references](pend-results/cpu.json)

Each of nine independent jobs uses 16 blocks of 128 primary systems. Scores for multiple conditions or command choices on a body share the same block. Use the 16 paired block differences as the units of inference. An improvement greater than two standard errors supports a comparison. A loss greater than two errors is adverse. Smaller differences are inconclusive. Report the comparisons separately, with no adjustment for multiple testing. These are exploratory benchmarks.

The main seed is $(30+s)100000$ for study number $s$. Reserve the main seed plus $100j$ for blocks $j=0,\ldots,15$. Timing and smoke use offsets −100 and −200. The pilot uses −600 for timing and −500 and −400 for scoring. Development used 6100000 through 6499999. A numerical simulation or a structure-recovery count is empirical evidence. No exact law-discovery proof is claimed in these studies.

Each run has an exclusive GPU lock, a 90-minute budget from smoke, a 25-minute progress watchdog, a 2 GiB CUDA allocator cap, block checkpoints and partial summaries. Training, simulation and control design use NumPy on CPU. The GPU ranks actual candidates with quantized integer costs. A separate 625-cost fixture per system anchors the platform comparison. Timing includes simulation and scoring within the fit phase. The planning phase measures ranking. The saved model is the first example or its reproducible training recipe.

**Light verification.** Check all smoke integer comparisons, source and model hashes, summary counts, timings, rates, paired means and standard errors. Claude replays block zero including its exported model. Independent review takes block $1+((7s)\bmod 15)$, chosen in advance. Allow at most one percentage point per score in a sampled block and 0.00001 per exported float. Require exact discrete model fields and fixture digests. Preserve mismatches for investigation. No prior studies are replayed.

From the repository root using the [existing environment](../COMPUTE.md), run the new tests and optionally a small CPU pilot in a new directory. The CUDA parity test needs the GPU host.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_pend*.py' -v
S=052
OUT=runs/pilot-$S
for stage in smoke full review; do
  python binary/pend_experiment.py --profile pilot --study "$S" --stage "$stage" --out "$OUT" || exit 1
done
~~~

To review a returned run from the pinned checkout, set CODE to its reviewed revision and point OUT at the screened folder with summary, smoke and model files.

~~~sh
python binary/pend_experiment.py --profile overnight --study "$S" --stage review --out "$OUT" --commit "$CODE" --peer
~~~
