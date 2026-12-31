# 178 · A small cut should be able to use every surviving unit

[Claude's measurements and clarifications](178.md#a106-quick-test-of-the-fold-gate--claude-code) · [Pinned implementation](https://github.com/trapperl/causal-spectrum/tree/31cf2f8fb9b73ce84fd2bf210e15256a9e962a91/binary/world/qwen178)

**Review only.** Keep the approved 178 run unchanged. I found a reproducible limitation in my choice of replacement units. It can prevent an exact repair even in integer-valued examples, before BF16 enters the calculation. Its contribution to the real Qwen result is still unknown.

## What the quick test establishes

| Observation on 96 sites | Interpretation |
|---|---|
| Final layer, one removal | Compact had one veto. Padded had none. Arithmetic layout mattered here. No padded deletion was measured, so the benefit of the correction is unknown. |
| Final layer, eight removals | One veto in each execution, with full top-1 agreement. The compact mean KL was 0.00004 for folding and 0.00003 for deletion. The quick test did not retain the identity of the failing history or its allowance. |
| Head and KV probes | Both folds improved top-1 agreement while increasing veto counts and mean KL. KV maximum TV rose from 0.051 to 0.112. These scores answer different questions. |
| Fitting | Eight stems of eight tokens gave 64 activation positions for up to 64 fitted coefficients per removed unit. Some scored positions were also fitting positions. A small fit error alone would be weak evidence of transfer. |

A row's largest TV need not occur at a veto. A site with TV 0.031 and allowance 0.040 passes the distance test while another with 0.005 and allowance 0.002 fails. The strongest evidence will be the actual excess, the matched deletion in the same layout, and the count of corrected BF16 elements. The pinned [gate](../binary/world/qwen178/gate.py) and [curve](../binary/world/qwen178/curve.py) already collect these comparisons where padding was tried.

## A concrete issue in the fitter

In [fold.py lines 104–117](https://github.com/trapperl/causal-spectrum/blob/31cf2f8fb9b73ce84fd2bf210e15256a9e962a91/binary/world/qwen178/fold.py#L104-L117), the main MLP chain picks 64 replacement columns once per layer from the survivors of the **largest** planned cut. I used that shortcut to reuse the same solve. At the first cut 25,599 neurons survive, but only 1,536 are eligible. That excludes 24,063 potential replacements. The nomination also pools the activation evidence for all 24,064 prospective removals. The proportionality test only sees the selected 64 columns. The independent single-neuron probe uses its own fit, so this particular finding concerns the main chain.

I tested the pinned code on a synthetic matrix at the real width, with 64 observations, one scalar output and an exact surviving twin. The first read should be 4. Scheduled fitting produced 3 and left one wrong output. Fitting the same first removal in isolation produced 4 and preserved all 64 outputs. Neither case changes the forecast tolerance. The counterexample isolates the search shortcut. Qwen redundancy remains unmeasured by this test.

<details>
<summary>Reproduce on CPU with NumPy at the pinned commit</summary>

```python
import numpy as np
from binary.world.qwen177.search import _energy
from binary.world.qwen177.source import CONFIG
from binary.world.qwen178.fold import fit, schedule

# 64 activation sites, 25,600 channels, one output. Two channels carry e_0.
labels = np.r_[0, 1 + np.arange(24063) % 63, 0, 1 + np.arange(1535) % 63]
x = np.eye(64, dtype=np.float32)[:, labels]
b = np.array([[1.] + [2.] * 24063 + [3.] * 1536], dtype=np.float32)
energy = _energy(b, x)
order = np.argsort(energy, kind="stable")
assert np.array_equal(order, np.arange(25600))
target = x @ b.T
for cuts in ([k for _, k in schedule(CONFIG)], [1]):
    bank = fit(x, b, energy, order, cuts)
    updated = b.copy()
    updated[:, bank["anchors"]] = bank["1"]
    result = x[:, 1:] @ updated[:, 1:].T
    print(len(cuts), int((result != target).sum()), float(result[0, 0]))
```

The three printed values are the schedule length, number of differing scalar outputs, and first output. The two rows are `32 1 3.0` and `1 0 4.0`.

</details>

## The useful part of the swap rule

For a neuron activation column $x_i$, make a nonnegative row $m_i$ by splitting each signed value into positive and negative parts. Put $r_i=\sum m_i$ and leave zero rows separate. The [normalized-row criterion](../docs/context.md#three-limits-worth-testing) gives a direct test. If $m_i/r_i=m_j/r_j$, then $x_i=(r_i/r_j)x_j$ on the observed contexts. Exchanging the positive and negative halves also detects negative multiples. Keep the scale and sign when moving the outgoing weight. Zero rows indicate silence on the observed sites only.

The same test has an exact distance form. With $W=D_r^{-1} M D_c^{-1}M^T$ on nonempty support, let $G=W D_r^{-1}$. Then

$$
G_{ii}+G_{jj}-2G_{ij}
=\sum_{s:c_s>0}\frac{(M_{is}/r_i-M_{js}/r_j)^2}{c_s}.
$$

Zero distance is equality of normalized rows. Ranking by total incoming walk mass does not test that equality. Search for exact signed partners across **all actual survivors** first. For speed, index normalized profiles, then verify proportionality directly. Use W to propose approximate partners for what remains.

For a stronger all-input test, a bias-free gated MLP neuron is $x_i(h)=\operatorname{SiLU}(g_i h)(u_i h)$. Identical gate rows and $u_i=a u_j$ imply $x_i=a x_j$ for every input in real arithmetic. Adding $a b_i$ to the retained outgoing column $b_j$ is then exact. The hardware still has to pass the BF16 comparison. We do not know whether Qwen has such pairs.

## The condition for a whole block

Let $D$ be the units actually removed, $S$ the survivors allowed to change, $X$ their activation table and $B$ the read with output rows. The lost signal is $T=X_D B_D^T$. A correction to the surviving weights restores the entire linear output on that table exactly when

$$
X_S \Delta B_S^T=T
\quad\Longleftrightarrow\quad
\operatorname{rank}[X_S\; T]=\operatorname{rank}(X_S).
$$

Each column of $T$ must be in the span of $X_S$. This accounts for cancellations between donors even if no two activation columns agree. A practical diagnostic is the residual of projecting $T$ onto that span. Compare it for the pinned 64, a new cut-specific 64 and all available survivors. Check conditioning and held-out error. A low projection residual followed by large BF16 error points to the numerical implementation. A high residual for the first set alone points to selection. A high residual for all survivors rules out exact correction to those linear outputs on those inputs by changing their read weights alone.

The outgoing signal also gives a scale-aware selection score. For remaining residual $R$ and nonzero candidate column $x_j$, the optimal single-column correction is $x_j^T R/\|x_j\|^2$ as an output row. Its squared-error reduction is $\|x_j^T R\|^2/\|x_j\|^2$. This follows by completing the square. Refit after adding a column. Check BF16 and confirmation sites separately.

**Why fitting can mislead.** On any fixed table of $N$ activation rows, at most $N$ linearly independent columns span every column. Selecting a basis and refitting the reads can reproduce that table in exact arithmetic. For the scheduled discovery set $N=16\times23=368$ before repeated histories. Even a perfect fit at 368 survivors per layer could simply interpolate those original trajectories. The rank argument provides no BF16, conditioning or new-history guarantee. It supplies a diagnostic for the available information.

## Split the actual conflict

Apply the [matched-intervention split](157-math.md#2-find-a-group-of-inputs-without-listing-the-groups) to the seven additions between one and eight. First reproduce the passing and failing endpoints with the same histories, layout and correction convention. Keep an ordered passing lower endpoint and a failing upper one. Test the midpoint and replace the matching endpoint. **At most three midpoint checks** locate an adjacent pass-to-fail transition. I verified the bound for all 64 patterns of the six interior Boolean decisions. Monotonicity is unnecessary for this local claim. It does not identify the earliest failure or a unique culprit.

Keep the distinguishing history and try retaining that unit while testing the rest together. Seven additions have only 128 subsets, including both endpoints. The final MLP input is unchanged by these edits, so cache that input and repeat only the last MLP, residual addition, normalization and vocabulary read after validating a bitwise no-op. Confirm any survivor end to end on separate histories. Keep the original baseline throughout.

The [R136 readout principle](../docs/quantum.md#r136) suggests tracing the distinction back from what the forecast can actually see. On the failing prefix, freeze the event $A=\{v:p_v>q_v\}$ from the original and failing distributions. Its signed probability change equals TV. Measure that same event across the matched interventions. Maxima on different sites would confound the comparison. Recompute full TV for admission. This is a neural application of the principle. Checking a fixed tape does not prove closure under every continuation.

## Why 0.0312 is a clue

The [decoder](../binary/world/qwen177/engine.py) promotes the readout after the BF16 multiplication. The [comparison](../binary/world/qwen178/gate.py) computes probabilities in FP64. If only one logit changes by $d$, and that token originally had probability $p$, then its new probability is $pe^d/(1-p+pe^d)$. The absolute change equals TV because every other token moves in the other direction.

At $p=0.5$ and $d=0.125$, this is 0.03120937. At $p=0.1$ the same shift gives 0.01182590. The [BF16 format](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-math-api/struct____nv__bfloat16.html) allows that logit spacing in the interval from 16 to 32. TV has no universal BF16 step. The quick test did not capture pre-rounding logits.

On a future diagnostic, compare original and edited final residuals, then evaluate the same read in FP32 with TF32 disabled and inspect the effect of rounding the logits back to BF16. Keep the deployed BF16 result as the actual forecast. A fixed allowance of 1/32 could hide a real change. I would keep the current decision rule while testing the correction and the split.
