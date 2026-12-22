# Which differences can an encoder ignore?

A two-bit pattern has four possible spellings. In the first [experiment](../jepa_context_experiment.ipynb), 00 and 01 always fit exactly the same surrounding assignments. The strings 10 and 11 do different jobs. Deleting the second bit would lose a real distinction. One solution is to learn when that bit matters.

## Interchangeability in finite tables

Fix a block of variables. Assume that each relevant table contains the entire block. A context identifies both the table and a specific assignment of its other variables. Associate each observed block pattern with the set of contexts in which the table permits it.

**Claim.** Equality of context sets gives the coarsest partition of the patterns that preserves each table entry under arbitrary substitutions within a class.

**Proof.** If two sets differ, choose any context in their symmetric difference. Substitution in that context changes acceptance. Conversely, if the sets agree, any substitution within a class preserves acceptance in every incident table. Apply substitutions one block at a time to extend this to several blocks. Each permissible class has at least one representative. This proves both sufficiency and maximality of the merging rule. Global equivalence can be coarser if some local contexts never arise together.

See the [original representation study](../research/bqp-cancellation-geometry/sudoku/representations.md) for the role of block discovery, the experimental controls and the limits of the argument.

## A spectral version of the same criterion

Write $M$ for the binary pattern-by-context table with empty rows and columns removed. Let $r=M\mathbf 1$, $c=M^\top\mathbf 1$, $s=\sum_i r_i$ and $D_v=\mathrm{diag}(v)$.

Choose context $j$ with probability $c_j/s$, then independently draw two patterns with replacement from that column. The symmetric pair distribution and its marginal are

$$
\Pi=\frac{1}{s} M D_c^{-1} M^\top, \qquad p=r/s.
$$

Under exact centering and whitening, the population objective minimizes the expected squared distance of paired representations. With $Z$ the matrix of row embeddings, its value is $2k-2\operatorname{tr}(Z^\top\Pi Z)$ for width $k$. Whitening means $Z^\top D_p Z=I$. Centering imposes $Z^\top p=0$. Set $V=D_p^{1/2}Z$. The columns of $V$ are orthonormal and orthogonal to $\sqrt p$. Maximizing the trace therefore selects the leading eigenvectors in that subspace of

$$
K=D_p^{-1/2}\Pi D_p^{-1/2}=B B^\top, \qquad B=D_r^{-1/2}M D_c^{-1/2}.
$$

**Claim.** If all positive eigenmodes except the global constant are retained, two embeddings are equal exactly when the original binary rows agree.

**Proof.** The positive eigenspace of $K$ is the column space of $B$. The removed unit vector $\sqrt p$ becomes the constant column after multiplication by $D_p^{-1/2}$. The embedding augmented with that constant thus spans exactly the columns of $D_r^{-1}M$. Equality of two rows is preserved by this change of spanning columns in either direction. Two nonempty normalized binary rows coincide exactly when their supports coincide. This recovers the interchangeability criterion.

## Three limits worth testing

1. **Weights.** With nonnegative counts the same argument recovers equality of conditional distributions. Identical support alone no longer suffices.
2. **Width.** Rank minus one dimensions suffice. A narrower embedding can lose a distinction, as in section 5 of the notebook. Repeated eigenvalues at a cutoff leave a choice of subspace. With three disconnected groups, remove just the single global constant and keep the other two unit modes.
3. **Sampling.** Seeing an outcome once does not establish equivalence. The sampling experiment controls how much of the neighboring context remains visible while keeping the draws identical.

The neural example uses a soft covariance penalty and a shared identity predictor. Its successful fit is empirical. The spectral proof applies to the exact constraints above. The [four-switch JEPA](../jepa/README.md) applies the spectral construction to intervention outcomes. For a dynamic extension see [quantum readouts and predictive memory](quantum.md). For the distinction between principal components and cross-model alignment see [DINOv2 and JEPA](dinov2.md).

## References

- [Balestriero and LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*, §2.1 and Appendix A.2](https://arxiv.org/abs/2610.39302)
- [Johnson, El Hanchi and Maddison, *Contrastive Learning Can Find An Optimal Basis For Approximately View-Invariant Functions*, §3](https://arxiv.org/abs/2210.01883)
- [Li, *Same-State Pairs Make One JEPA Proof of the Platonic Representation Hypothesis Vacuous*](https://arxiv.org/abs/2611.16182)
