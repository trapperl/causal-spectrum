# 024 · The autonomous experimenter

Can a visual learner turn observations into mathematical operations, decide which experiment to perform, and reuse the operations to learn faster in a new world? [021](INQUIRY-RESULTS.md) found a useful saturation law with a human-directed second analysis. Here the search, grouping, compression, acceptance, transfer and rejection steps are all automatic and fixed before testing. Each block starts empty.

## Decisions fixed before the final run

Use 16 independent blocks. A block shares the physics parameters and the source library among its targets. Treat the 16 paired block differences as the sampling units. A required gain must exceed two standard errors of that mean. Below minus two standard errors is adverse. Call everything in between inconclusive. Report each decision separately. These exploratory comparisons have no multiplicity correction.

| Question | Prespecified evidence |
|---|---|
| Did it learn reusable operators? | Both source shapes covered at absolute cosine similarity ≥0.98 in at least 12 of 16 blocks. Active must beat cold on early_precise and the no-library refit on same_data. |
| Does experimental design help? | Require active over random and spread on early_precise. Separately require active over fixed to claim a benefit over a planned schedule. |
| Can it combine previously separate responses? | Require active over cold on mix_precise and at least 75% mix_use after two probes. |
| Does it reject inappropriate knowledge? | At least 90% alien_reject and 95% null_reject for active. Also report alien forecast accuracy. Rejecting the library alone does not imply accurate prediction. |
| What does compression cost? | Report active minus raw on early_precise. Require its gain minus two standard errors above −0.03 for retention within three points. Report actual coefficient counts and raw table length. |
| Does knowledge improve control? | After two probes require active over cold and random on goals. Report the fixed design too. |

No scoring outcomes enter learning. The 0.025-pixel tests address the ceiling seen with a 0.10-pixel threshold on development worlds. A development version maximizing only total disagreement concentrated on redundant observations. It remains as the spread control. Development used seeds below 2590000. The CPU pilot, smoke and timing use separate reserved seeds.

## Apparatus and assumptions

The [simulator](scientist_scene.py) isolates one horizontal actuator in the 32 by 32 noisy, textured camera of 012. Each trial begins at rest at a new random position. Four commands $u$ are drawn from −1, −½, 0, ½, 1. The command filter $z_t=(z_{t-1}+u_t)/2$ starts at zero. After each press the glider travels $h(z_t)$ pixels, wrapping at the edge. The unknown response is odd with unit calibration at one. The learner knows the filter, odd symmetry, calibration, time step and pixel geometry. The camera supplies four blank exposures, then an initial frame and four post-command images per probe. Position is estimated from the image residual with a periodic centroid. No true positions, response labels, shape parameters or velocities are supplied to the learner.

This controlled apparatus trades 021's two-dimensional free flight for repeatable interventions. The 625 four-press paths cover a discrete input grid up to magnitude 30/32. No claim is made about general perception, unrestricted expression invention or behavior beyond this domain.

In each block, 32 source worlds contain either a smooth saturation residual or a wavy residual added to linear motion. The two shapes are generated separately with new parameters per block. The final 32 targets comprise 16 new single responses, 8 additive mixtures never shown in the sources, 4 higher-frequency unfamiliar responses and 4 perfectly linear controls. Each has an independent camera and independently sampled gains. Across the study there are 512 source and 512 target worlds. These are fresh instances with a known relationship, not 1,024 independent physics families.

## How the scientist works

1. **Propose explanations.** The [learner](scientist_model.py) begins with a linear response and two smooth Gaussian process priors of different length scales for the residual. Each probe contributes four relative displacements. Their likelihood accounts for shared first-frame noise. Integrate out unknown coefficients, give each hypothesis equal prior weight, and update by marginal likelihood. Use the current most probable explanation for prediction. A later observation can reverse the decision.
2. **Design the next experiment.** Combine uncertainty within and between hypotheses. Five pivoted Cholesky directions around their weighted mean supply ten candidate curves. The [planner](scientist_plan.py) enumerates all 625 paths. For each path the four successive displacements have five signed differences between paired curves, forming a matrix $D$. Maximize $\det(DD^\top+N)$ where $N$ has diagonal 10 and adjacent entries −5 for shared camera noise. Differences are rounded at scale 64 and clipped to ±48. This rewards four distinct sources of evidence. It approximates information gain. The first probe uses only prior knowledge. Each subsequent probe uses the measurements so far.
3. **Perform and check.** Execute six selected probes per source. Independently reserve a seventh random sequence to validate any proposed compressed rule. Exclude the six probes and their sign reversals. Keep the first six estimates frozen during this check.
4. **Invent a library.** Subtract linear motion, omit near-zero residuals, group by absolute cosine similarity ≥0.94 around the most connected unused curve and align signs and amplitudes. Each cluster of at least two contributes a median response. Search 54 rational forms by varying numerator length and denominator, fitting on even grid points and testing on odd ones. Penalize each free numerator coefficient and nonzero denominator by 0.00012 in mean squared error. Refit on the reached grid. Store up to four operators. A rule is admitted only when its group error on the independent probe falls below a quarter of the linear residual error. The amplitude used for this decision is estimated only from the six original probes.

$$
G(z) = \frac{z(1-z^2)}{1+c z^2}\sum_{j=0}^{d-1}a_j z^{2j}, \qquad 1\le d\le6.
$$

5. **Reuse or decline.** Freeze the library before generating targets. Add each accepted operation and every pair to the hypothesis space. Fit local weights for $h(z)=z+\sum_j b_jG_j(z)$ using target observations. The learner may choose a linear or flexible model instead. Only the reusable mathematical operators pass from source to target. The original curves remain available to the raw control.

The operator grammar and linear combination rule are human choices. The system learns how many operations to keep, their coefficients, shape, denominator and their usefulness on new tasks. This tests whether it can create and reuse functions within that vocabulary.

## Controls and scores

| Arm | Library | Probe selection |
|---|---|---|
| active | Learned formulas | Adaptive determinant |
| random | Same formulas | Uniform random commands |
| cold | Empty | Adaptive determinant |
| fixed | Same formulas | Greedy D-optimal design computed once from the broad prior without any observations |
| raw | Uncompressed 33-point median curves from the same accepted clusters | Adaptive determinant |
| spread | Same formulas | Largest total pairwise disagreement across all four cumulative positions |

All six arms receive four resettable probes with identical initial positions and noise for each trial. A no-library refit gets the exact images as measured by the active arm on the first two probes to isolate inference from probe choice. Creating the library has an upfront cost. Faster target learning means fewer target observations for a given accuracy.

After freezing all four estimates, sample 64 matched held-out paths per target without replacement, excluding the probes and their sign reversals across all arms. Evaluate final horizontal displacement after four presses. The evaluator also sets eight new displacement goals per world uniformly in ±2.5 pixels. With the second estimate frozen, search all 625 paths for each goal, then execute the winning commands in the simulator. Count success within 0.10 pixel including unreachable goals.

- **after1 through after4** measure forecast hits within 0.10 pixel. **single2**, **mix2**, **alien2** and **linear2** split the second score. **late_mix** repeats mixtures after four probes.
- **early** pools forecasts after one and two probes on singles and mixtures. **early_precise** tightens that threshold to 0.025 pixel. **same_data** uses this stricter measure on the exact same active observations. **mix_precise** scores mixtures only after two probes at 0.025 pixel.
- **recovered2** and **recovered4** require root mean square response error ≤0.05 over positive grid entries 1 through 30. **single_use** and **mix_use** check selection of one or two stored operators on the respective cases. They do not themselves verify correctness. **alien_reject** checks that no stored rule wins, **null_reject** checks selection of the linear model, and **reject_linear** checks rejection of linearity on nonlinear targets. All selection checks use the second probe.
- **source** records blocks with two accepted rules, coverage of both source shapes, individual coverage and independent source forecast hits. The model export stores block zero's formulas and a first target example. Decode each operator with scientist_model.evaluate and pass the resulting list into Scientist(n, operators).

## Reproduction and computation

Production uses 2600000 + 100 times the block index, 0 through 15. Source and target backgrounds use separate offsets +10000 and +20000. Other streams isolate shapes, gain selection, camera noise, controls and tests. Smoke uses 2599800 with eight worlds per phase and full timing uses 2599900. The CPU pilot uses two blocks at 2599500 and 2599600, timing at 2599400.

CPU fits the priors, processes camera images, compresses operators and scores results. CUDA computes integer searches over interventions and goals. Smoke compares every CPU and CUDA score, including an independent fixture from 012. Per world the fixture, six source searches, sixteen adaptive target searches and 48 goal searches total 71 × 625 = 44,375 comparisons. Smoke checks 355,000 costs, then times one production-size block. Full blocks save individual scores, denominators and fixture digests. Public replay requires identical discrete fields and fixture digests, saved floats within 0.00001 and scores within one percentage point per column per block.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s binary -p 'test_scientist*.py' -v
python binary/scientist_run.py --study 024 --profile pilot --stage smoke --out runs/pilot-024
python binary/scientist_run.py --study 024 --profile pilot --stage full --out runs/pilot-024
python binary/scientist_verify.py --summary runs/pilot-024/summary.json --all
~~~

On CPU the CUDA test may skip. For a published run pass the downloaded summary beside its smoke and model files to the same verifier.
