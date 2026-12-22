# DINOv2, principal components and alignment

**Where the rotation enters.** [Oquab et al., DINOv2](https://arxiv.org/abs/2304.07193) learn visual features through teacher–student training. The student learns from the teacher's image-level targets across views and from targets for masked patches. See [section 4](https://arxiv.org/pdf/2304.07193#page=5).

Three operations appear close in a diagram but answer different questions.

| Operation | Question | Where to look |
|---|---|---|
| Change a view or hide patches | What content can a model recover across views? | DINOv2 training objectives |
| Project patch features onto principal components | Which spatial patterns appear in the learned features? | DINOv2 [Figures 1, 9 and 10](https://arxiv.org/pdf/2304.07193#page=18). Figure 10 illustrates patch matching. |
| Fit an orthogonal map between embedding spaces | Can a single change of coordinates align independently learned representations? | [Balestriero and LeCun, Figure 7 and Table 2](https://arxiv.org/html/2610.39302v1#S3) use frozen DINOv2 features as an image reference. |

For row embeddings $X,Y$ of equal width, an orthogonal alignment minimizes $\\|XQ-Y\\|_F^2$ subject to $Q^\\top Q=I$. If $X^\\top Y=U\\Sigma V^\\top$, an optimum is $Q=UV^\\top$. It preserves pairwise distances. A translation can be handled separately by centering both sets and restoring the target mean. An orthogonal change of basis cannot recover a distinction already erased by the encoder.

The [context experiment](context.md) diagonalizes a normalized training-pair matrix. DINOv2's visualizations use feature covariance. Their eigenvectors answer different questions. To test this experimentally, freeze both encoders, fit alignment on held-out calibration pairs and evaluate retrieval on disjoint examples. This repository has not run that cross-modal experiment.
