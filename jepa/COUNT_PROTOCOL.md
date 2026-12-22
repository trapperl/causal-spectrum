# Counting noisy response groups

## Question and primary result

How often can a spectral estimator recover the number of possible responses without seeing the count, simulator labels or noise level? Test 3, 4 and 8 outcomes, plus controls with 1 and 5. Report exact count recovery and held-out grouping quality for each count and noise level. The primary representation is the earlier hidden layer of the frozen four-switch baseline JEPA. Image changes are a reference. Do not select a representation, parameter setting or checkpoint using the answers.

Use the same hyperparameters for all experiments. Search every integer from 1 through 16. Fit on 512 independent noisy examples per panel. Use 2,048 fresh examples to score the groups. Each condition has 20 panels across seeds 11, 22, 33, 44 and 55 and four displays per seed. The displays share the encoder within a seed. Reuse the clean samples and underlying noise draws across noise levels and representations. Do not treat these comparisons as independent.

## A world where rank cannot give the answer

Use a 16 × 16 image with the same background and four display regions as the earlier task. Each display has two fixed random orthonormal patterns with zero pixel sum on a 4 × 4 patch. Mix the patterns with sine and cosine at equally spaced angles and a random phase. Each response has Euclidean norm 2, the energy of the previous flash. All numbers of outcomes from three upward occupy the same two-dimensional signal space. The one-outcome control always shows the same pattern. Draw each observation independently and uniformly. No balanced counts, labels encoded in ordering, or supplied cluster sizes.

Add independent Gaussian noise to the observed change at every pixel, with standard deviation 0, 0.01, 0.10, 0.25 or 0.50. Use noisy training and test observations. Feed the estimator either the observed change or the difference between hidden activations before and after the change. Training and test examples have separate background layouts. Models and calibration data never see a clean version of a noisy sample alongside it.

## Estimator and checks

Center training features, estimate a signal subspace from the strongest ratio of adjacent covariance eigenvalues among the first 16, requiring a ratio of at least 1.8. If the feature variations are negligible or there is no such break, report one group. In the resulting space build a Gaussian context table with bandwidth 1.5 times the median distance to the 20th neighbor, with a numerical floor for repeated clean signals. Count the strongest gap among the first 16 nontrivial transitions in the spectrum of the normalized shared-context kernel, including the constant mode in the count. Use the inferred count to fit cluster centers. New observations are assigned to the nearest fitted center after the training projection.

Score exact count hits, count histograms, and the adjusted Rand index on held-out examples including runs with a wrong count. Also report classification accuracy using one majority label per cluster assigned with calibration truth after fitting. This latter diagnostic can favor over-splitting. Use the adjusted Rand index for partition quality. Compare against the previous connected-component count. Record any follow-up changes or alternative estimators separately.
