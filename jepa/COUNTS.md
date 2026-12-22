# Can the model count noisy response groups?

**With equally spaced, equally likely responses, it found all 3, 4 and 8 groups in all 60 trials at noise level 0.25.** At twice that noise, it missed eight in every trial. A follow-up recovered all eight in 20 of 20 trials by averaging the model's hidden features over four independent views of each event.

We fitted a spectral grouping algorithm on a frozen JEPA's hidden features. The algorithm received an unlabeled matrix. It could return any count from 1 to 16, including counts outside the requested set. It saw neither the true count nor the noise level. We used existing encoders and trained no new action predictor in this experiment.

[Protocol](COUNT_PROTOCOL.md) · [Primary results](results/counts.json) · [Uneven and continuous controls](results/count-stress.json) · [Repeated views](results/count-views.json) · [Run locally](#reproduce)

## How often did it find the exact count?

Each cell is the number of correct counts in 20 trials, with four displays for each of five independently trained baseline JEPAs. Displays within a seed share that encoder. Noise is the standard deviation of added Gaussian noise per pixel. A change image has Euclidean norm 2 before noise. These levels are specific to this simulation.

| True groups | Clean | 0.01 | 0.10 | 0.25 | 0.50 |
|---|---:|---:|---:|---:|---:|
| 3 | 20 | 20 | 19 | 20 | 19 |
| 4 | 20 | 20 | 20 | 20 | 17 |
| 8 | 20 | 20 | 20 | 20 | 0 |
| 1, control | 19 | 20 | 20 | 20 | 20 |
| 5, control | 20 | 20 | 20 | 20 | 15 |

At 0.50 with eight outcomes, 17 trials inferred three groups and three trials inferred one. The exceptional three-outcome trial at 0.10 inferred four groups. The clean one-outcome control also exposed a false split into 13 groups in one trial. Count recovery is imperfect even on simple data.

### Were observations assigned to the right groups?

Every trial used 512 training events and 2,048 new test events. The adjusted Rand index measures whether pairs of events were grouped together correctly, with 1 indicating agreement and 0 indicating chance-level agreement. The averages include trials with the wrong count.

| Outcomes | Index at 0.10 | At 0.25 | At 0.50 | Class accuracy at 0.25 |
|---|---:|---:|---:|---:|
| 3 | 0.993 | 1.000 | 0.930 | 100.00% |
| 4 | 1.000 | 1.000 | 0.787 | 100.00% |
| 8 | 1.000 | 0.975 | 0.273 | 98.90% |

For class accuracy only, the scorer maps each discovered cluster to the most common training label in that cluster after fitting. Several clusters can get the same label, so this score can conceal extra splits. Neither class labels nor test events enter the fitting procedure.

## What helped at high noise?

In a follow-up, we generated fresh response patterns and scenes at noise 0.50. We held the number of events fixed. Each event had up to four independent noisy observations of the same underlying response. We averaged hidden feature changes for each event before fitting and assigning groups. Four views cost four times as many observations and require knowing which views belong together.

![The same 2,048 test events at noise 0.50 projected into the learned two-dimensional space. One and two views yield three centers. Four views yield eight.](results/count-views.png)

This example is seed 11, display 0. Color encodes the true outcome for visualization only. Each plot uses a projection fitted on training events, aligned to the first panel by an orthogonal transformation. Black crosses show fitted centers. The example and table come from the [repeated-view experiment](count_views.py), which used fresh samples, so the single-view counts can differ from those in the primary table.

| Outcomes | One view | Two views | Four views | Four-view adjusted Rand index |
|---|---:|---:|---:|---:|
| 3 | 16/20 | 20/20 | 20/20 | 1.000 |
| 4 | 18/20 | 20/20 | 20/20 | 1.000 |
| 8 | 0/20 | 0/20 | 20/20 | 0.970 |

With four views the eight-outcome models assigned 98.66% of new events to the correct class on average. This experiment assumes independent sensor noise and an unchanged response across views. It does not test changes in viewpoint or motion.

## Where the estimator can mislead

- **Uneven responses.** We varied the angular spacings and made the most frequent group four times as likely as the rarest. At 0.25, exact counts fell to 13/20, 20/20 and 13/20 for three, four and eight outcomes. At 0.50 these fell to 0/20, 3/20 and 0/20. This follow-up changed both spacing and frequency.
- **Continuous variation.** When every angle was possible, there were no discrete groups. At 0.25 the algorithm returned three groups six times and five groups fourteen times. The largest eigenvalue gap can reflect smooth geometry. The [adaptive observation experiment](STOPPING.md) tests whether repeatability can teach the system when to withhold a count.
- **Raw images.** At 0.25 the same estimator on pixel changes found the correct count in 19/20, 20/20 and 20/20 trials. At 0.50 both pixels and hidden features missed eight every time. These trials provide little evidence that the frozen network improves counting over pixels.

## How the project mathematics enters

The [previous graph](DISCOVERY.md) counted exactly disconnected components. At 0.25 it missed the count in all 60 requested hidden-feature trials. Noise can join groups with weak links. The new estimator looks for a gap in the spectrum of the [normalized context kernel](../docs/context.md).

1. For each display, the simulator draws two random orthonormal, zero-sum visual patterns on a 4 × 4 region of a 16 × 16 frame. Each possible outcome is a different mixture around a circle. Three, four and eight outcomes all have the same total brightness and span two signal dimensions. The estimator receives no angles or pattern templates.
2. Subtract the 896-dimensional hidden activation of a reference frame from the activation of its noisy future. This uses the earlier layer of the frozen [four-switch baseline teacher](README.md) at step 320. The pixel comparison uses the same scenes and noise.
3. Center the training observations and project onto the leading covariance directions up to the largest adjacent eigenvalue ratio among the first 16 transitions. A ratio below 1.8 or negligible variance returns one group. This heuristic estimates a signal subspace. It can fail if the directions have very unequal strengths or no clear boundary.
4. Give nearby projected examples higher shared-context weights. For distances between points $z_i,z_j$, let $M_{ij}=\exp(-\lVert z_i-z_j\rVert^2/(2h^2))$. The bandwidth is 1.5 times the median distance to the 20th neighbor, floored at 1% of the root mean squared pair distance and a small numerical minimum. For the diagonal matrix of row sums $D$, set $B=D^{-1/2}MD^{-1/2}$.
5. Sort the eigenvalues of $BB^\top$ in descending order. Choose $k$ maximizing $\lambda_k-\lambda_{k+1}$ over 1 through 16, counting the constant mode. Fit $k$ centers in the projected space by Lloyd updates with five deterministic starts. Assign unseen points to the nearest center.

The count heuristic extends the exact-component argument to noisy similarities. The continuous control demonstrates that it is not a proof of discrete structure. See the [estimator](count_groups.py), [simulation](count_experiment.py), [scoring](count_metrics.py) and [stress tests](count_stress.py).

## Reproduce

Use Python 3.12 from the repository root. The computation runs on CPU. The primary run fits 1,000 partitions across two representations, five group counts, five noise levels, five seeds and four displays. Summaries and individual trials are in the linked JSON files.

~~~sh
python -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -m unittest discover -s jepa -t . -v
python -m jepa.train --workers 3
python -m jepa.count_experiment --workers 3
python -m jepa.count_verify --workers 3
python -m jepa.count_stress --workers 3
python -m jepa.count_views --workers 3
~~~

The standalone archive includes the five baseline teachers and the primary fits. Skip the two training and fitting commands to verify the saved scores directly. Use a separate output directory for a fresh experiment. Each file under `runs/counts/` named by seed and display contains the projections, spectra and centers. Outcome counts appear in storage keys only to identify completed trials. The fitter takes only the observation matrix. Matplotlib is optional for regenerating the [figure](count_plot.py) with `python -m jepa.count_plot`. Floating-point results may vary slightly across systems.
