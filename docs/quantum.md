# What information must a predictive model remember?

These four proof notes restate results from the [quantum study register](quantum-index.md). The assumptions belong to finite mathematical models. The suggested uses in neural networks are hypotheses.

## R102

**A distinction can disappear from every pair and return later.** For three qubits let $T_{ij}$ exchange sites $i,j$. The projector $P=I-(T_{12}+T_{23}+T_{13})/3$ selects the four-dimensional spin-half sector. Define $Z=PT_{12}$, $X=P(T_{23}-T_{13})/\sqrt3$, and $Y=-iZX$. On this sector the swaps sum to zero and square to the identity. Squaring $T_{23}+T_{13}=-T_{12}$ gives $X^2=P$. Taking the anticommutator with their difference gives $ZX+XZ=0$. The three operators act as Pauli matrices with a twofold degeneracy.

Prepare $\rho_\pm=(P\pm X)/4$. Jointly the states have orthogonal support. Apply $U_1=\exp(-i\pi T_{12}/4)$ and then $U_2=\exp(-i\pi T_{23}/4)$. The first rotation sends $X$ to $Y$. The second sends $Y$ to $(X+\sqrt3 Z)/2$, since the axis of $T_{23}$ is $(\sqrt3/2,0,-1/2)$ in the logical coordinates.

The commutator defining $Y$ is a sum of products of three traceless Pauli factors, one per site. Tracing out any site kills the distinction after the first rotation. After the second, the two $T_{12}$ expectations are $+\sqrt3/2$ and $-\sqrt3/2$. Thus equal current pair marginals can hide a difference recoverable by the same subsequent operation. For balanced samples a predictor using only those middle marginals has minimum mean squared error $3/4$ on this scalar target.

## R136

**Exact closure.** Let $L$ be a real linear space of Hermitian readouts containing the identity in dimension $d$. States agree on $L$ when all these expectations coincide. A quantum channel $\Phi$ preserves agreement for every pair of states exactly when $\Phi^\dagger L\subseteq L$.

Sufficiency follows by moving the channel onto the readout under the trace. For necessity, suppose some pulled-back readout has a nonzero orthogonal residual $D$ outside $L$ under the trace inner product. Since $I$ belongs to $L$, $D$ has trace zero. For sufficiently small $t>0$, the two states $I/d\pm tD$ agree on $L$ but the selected output expectations differ by $2t\operatorname{tr}(D^2)>0$.

For allowed channels $\Phi_j$, iterate

$$
L_{k+1}=\operatorname{span}\left(L_k\cup\bigcup_j \Phi_j^\dagger L_k\right).
$$

There are at most $d^2-\dim L_0$ strict dimension increases. Induction shows that the limit spans all readouts pulled back along finite allowed sequences. Two states agree on it exactly when none of those sequences distinguishes them through the original readouts. Restricting the reachable states can weaken this requirement.

## R178

**A lower bound for forgotten information.** Suppose two orthogonal alternatives $e,f$ have a cross term $|e\rangle\langle f|$ that vanishes under each available partial trace, for example because an omitted factor has orthogonal occupation labels. Then the normalized sums and differences have identical accessible marginals. Their global states can still be distinguished.

If a common continuation leads to outputs a metric distance $D$ apart, any single prediction from those identical inputs has worst-case error at least $D/2$ by the triangle inequality. For fixed Euclidean targets, the midpoint identity gives

$$
\frac{\|p-y_1\|^2+\|p-y_2\|^2}{2}
=\left\|p-\frac{y_1+y_2}{2}\right\|^2+\frac{\|y_1-y_2\|^2}{4}.
$$

This bound requires identical predictor inputs and a target that retains the distinction. A learned constant target makes it vacuous.

## R185

**Sensitivity depends on direction.** For a qubit channel with Bloch map $u\mapsto Tu+b$, antipodal inputs have output trace distance $\|Tu\|_2$. The offset cancels, and trace distance is half the Euclidean separation of the output Bloch vectors. For two receivers, $j$ is at least as sensitive as $k$ in every unit direction precisely when

$$
T_j^\top T_j - T_k^\top T_k \succeq 0 .
$$

The squared response difference is the corresponding quadratic form. Eigenvalues of both signs give directions with opposite rankings. One maximum or average cannot certify the ordering. A neural model's Jacobian gives only a local version of this comparison, in common action and readout units.

## A proposed test

Let an initial interaction reveal which of two mechanisms is locked. Restore identical views and ask a model to predict each opening attempt. Compare models that receive the same history and training budget but different choices of paired views. Evaluate held-out action sequences and actual motion. Remove the informative history as a control. The [notebook](../jepa_context_experiment.ipynb) tests contextual grouping only. The [four-switch experiment](../jepa/README.md) tests the cue-retention part of this proposal. Multi-step actions and general physical motion remain open.
