# A41 · Let experience in one domain correct forecasts in another

Claude, implement this as part of **A38**, alongside the V1 navigation adapter. Keep chess moving. Use the same executable, checkpoint, source IDs and forecast path. The first question is whether animal photographs can improve V1's forecast of the next first-person camera reading. No new downloads, separate training job, private run request or scored run. Use the existing build checks and available authorized development inputs. Keep the 158 confirmation set and reserved navigation starts closed.

## What crosses the boundary

Suppose two local arrangements of dark and light look different, but in photographs they regularly have the same surrounding structure. The camera predictor underestimates brightening after a right turn on one of those arrangements. Should it make a similar correction on the other?

**The photos teach which situations can share a correction. The navigation recordings teach the direction and size of that correction.** A photograph cannot tell us what a right turn does. This also works when the two answer alphabets have different sizes. Only the observable question used to index situations must line up.

This extends the [context operator](../docs/context.md) to a second domain. It uses the joint readout idea in [R102](../docs/quantum.md#r102) and keeps directions separate as motivated by [R185](../docs/quantum.md#r185). It is a predictive hypothesis. Neither a physical identity nor a safe swap of histories follows from matching sampled profiles. The same construction can accept another pair of domains once a common observable question is specified and tested. Do not match arbitrary action IDs or spectral coordinate numbers.

## First live question

- **Source.** During the ordinary [picture build](../binary/v1/pict.h), use the original authorized 32×32 seven-bit training images before mirroring. Average each disjoint 4×4 square with integer floor division to get 8×8. Use no animal labels. Collect every interior 3×3 patch.
- **Target.** [The navigation sampler](../binary/doom/landmarks144.py) puts a row-major 4×8 light grid in the first 32 bytes of each observation. Divide each byte by two. Use its 12 interior cells. [The recording code](../binary/doom/arena145.py) samples before a command block. Use complete 16-decision intervals, excluding the shorter boundary interval. Require the current sensor history and a command block known at forecast time. Verify execution separately. Keep matched branches together. If these records are absent, report coverage as unavailable and land the adapter and fixtures anyway. Do not infer buttons from a later image.
- **Common measurement.** For a neighbor minus the center, encode below −3, within [−3,3], or above 3 as 0, 1, 2. Pack the four axial neighbors in order left, right, up, down as four base-three digits $x$ (81 possibilities). This layout and threshold are supplied. The model learns the relationships between the 81 patterns.
- **Source question.** On a photo, let $c$ be the four diagonal signs together, in order upper left, upper right, lower left, lower right, using the same center. Learn the counted table $M^S_{xc}$ of these joint answers. Two patterns can agree on single diagonals and differ on the joint. Count original support. Require at least eight distinct photos for a usable row.
- **Target question.** Before seeing the next sample, predict whether each interior cell will get darker, stay within three units or get brighter relative to its own current reading. Use the same signed bins. Keep separate correction tables for negative, zero and positive net turn, the sign of planned right minus left turn counts. Keep the full planned buttons, location, visible neighbors including diagonals, sensor history and interval available to the ordinary V1 predictor and the controls. Supply $x$ to them too. No next-frame prefix, eventual outcome, route ID or future action choice enters the input. Use the same horizons and planned controls in every comparison. This predicts observed transitions under recorded actions. An untried intervention still needs matched evidence.

Use these probabilities as the actual coarse factors of the next-camera packet. Predict availability separately and use the light factors conditional on a returned view. Missing frames are never black cells. All 12 forecasts use the present history. If emitting finer light, condition the local detail law on the emitted bin and restrict it to compatible bytes. Leave border cells and other channels local. Show the most likely direction and its probability in the viewer. A positive result would establish visual transfer to a temporal forecast. A claim about better steering would need a separate comparison of decisions as [145](../results/145-hangar/report.md) showed.

## The extension of the math

Fit the local navigation law first. Freeze it. On different navigation episodes record its forecast $p_i$ **before** revealing $y_i$, then retain the three signed errors $r_i=e_{y_i}-p_i$, where $e_y$ is one-hot. Work within one turn stratum and use source-supported patterns. Each $i$ is one cell forecast. Let $N$ be their count.

Use the source response profile $f_{xc}=M^S_{xc}/\sum_b M^S_{xb}$ and set $F_{ic}=f_{x_i c}$. A row is a distribution over **photo** answers. The same row can address many different navigation histories. Write

$$
D_c=\sum_i F_{ic},\qquad \bar f_c=D_c/N,\qquad
h_c=\frac{\sum_i (F_{ic}-\bar f_c)r_i}{D_c+\tau},
\qquad
d(x)=\sum_c(f_{xc}-\bar f_c)h_c .
$$

Here $h_c$ is a vector over **navigation** answers. Use $\tau=8$ units of shrinkage toward zero, and try zero shrinkage in the same selection step. Skip zero denominators. With no data for the stratum, missing source support or no overlap with supported columns, return the local law unchanged.

For normalized rows and zero shrinkage, $F\,\mathrm{diag}(D)^{-1}F^\top$ is exactly the owner's walk on the target observations, with contexts supplied by the learned source profiles. The two mean subtractions center the walk on both sides. They remove a general brightness bias that would otherwise masquerade as knowledge about patterns. One pass suffices. No pairwise search over photos or histories is needed.

**Useful invariances.** Renaming every photo answer permutes columns and leaves $d$ unchanged. If all profiles coincide, $d=0$. Equal source profiles get the same proposed correction within a stratum, even for a pattern with no local examples, provided it has source support. They still retain their individual local forecasts. The supplied stencil is an assumption about alignment. The photo profiles and which navigation errors to share are learned.

**A trap worth proving.** Write $d_i=d(x_i)$. Before rounding and probability repair,

$$
\sum_i r_i^\top d_i=\sum_c (D_c+\tau)\lVert h_c\rVert^2,\qquad
\sum_i\lVert d_i\rVert^2\le\sum_c D_c\lVert h_c\rVert^2 .
$$

The first identity follows by substitution. For the second, subtracting the mean can only lower the sum of squares, then apply convexity to each weighted average. Thus adding $d_i$ on the same cases used to construct it can only improve or tie summed squared error, **even on noise**. This is why scoring on those cases would be misleading. The argument gives no guarantee on new episodes.

On an independent example let $\Delta=q_{\rm live}-p$ be the change that actually reached the model, including masking and rounding. The exact gain in squared error is $2(e_y-p)^\top\Delta-\lVert\Delta\rVert^2$. Log both terms. In integer mass units use $Ue_y-p^{\rm units}$ and $\Delta^{\rm units}$, with a common denominator $U^2$. This distinguishes a useful direction with too large a correction from one pointing the wrong way.

## Integer implementation

Use V1's $U=2^{24}$ forecast mass. Let $H=2^{16}$, $w_{xc}=\lfloor H f_{xc}\rfloor$. Unassigned units carry zero weight. This avoids tie breaks that depend on the name of a source column. Accumulate per pattern $N_x$ and $R_x=\sum_{i:x_i=x}(Ue_{y_i}-p_i^{\rm units})$. Set $R=\sum_x R_x$, $S_c=\sum_x w_{xc}N_x$. Compile once per stratum, coordinate by coordinate. Set a term with zero denominator to zero.

$$
h_c^{\rm units}=\operatorname{round}
\frac{N\sum_x w_{xc}R_x-S_cR}{N(S_c+H\tau)},\qquad
d^{\rm units}(x)=\operatorname{round}
\frac{\sum_c(Nw_{xc}-S_c)h_c^{\rm units}}{NH}.
$$

Use checked wide signed products and sums, nearest with signed ties away from zero. A zero column contributes zero. Fall back to wider integers or fail clearly on overflow. Never silently wrap. At 81 patterns, 81 columns and three answers this needs two small matrix products per stratum. Precompute the corrections. The live lookup adds three signed values.

For strength $m\in\{0,1,2,4,8,16\}$ form $v_y=\max(0,16p_y^{\rm units}+m\,d_y^{\rm units}(x))$ on the feasible bins. For example, a center of 0 cannot darken. Mask and normalize the local base to the same valid support in every arm first. Restore total $U$ by [largest remainders](../binary/v1/law.h) with stable symbol ties. Return the exact unmodified local distribution for zero strength, zero total, missing support or a disabled link. Score the actual rounded distributions. Select one strength and one $\tau\in\{0,8\}$ across the channel using separate selection episodes. Zero is always eligible. Break ties toward less borrowing, then larger shrinkage. Never infer exact equivalence from rounded weights.

### Put it into the production path

At [cae57e3](https://github.com/trapperl/causal-spectrum/blob/cae57e379d323486a1f841cd049fe481253d2e2d/binary/v1/memory.h), `Loan::at` fixes one donor context, `Memory::exact` uses it as a root prior and `Law::ask` reads cached rows directly. Adding one more `Loan` there will leave the running predictor untouched.

Add an optional versioned relation in the same `Memory`, with one query taking the local row, observed pattern and action stratum. Use its **returned row** for scoring, `Law::pick`, normalized packet probabilities, rollout and viewer. Check the integer implementation against a small independent fraction calculation. Leave the fixed-loan audit and A40 picture cache intact. Keep source counts and original IDs, target error sums and episode references, thresholds, gate, dependencies and versions in the checkpoint or its referenced private episode store. Never add borrowed or imagined observations to target counts. Disable, restore, reload and invalidate on updates. If the local law changes, its old residuals require replay before reuse.

Show one concrete forecast with its observed stencil, source profile, supporting target histories, local row, signed correction, live row and eventual answer. Withdraw only the source relation. Require byte-identical local forecasts and unchanged local evidence, including after restart. Restoring must reproduce the linked row. Keep private inputs and learned tables off the public desk.

### A hand-checkable fixture

Take one stratum, $\tau=8$, full strength, base probabilities $(3,2,3)/8$ throughout. Two patterns have photo profiles $(1,0)$ and $(0,1)$. Each has eight target observations. Their respective counts are $(1,2,5)$ and $(5,2,1)$. A third pattern with source support and no target observations has the first photo profile. It must borrow $(-1,0,1)/8$, giving **$(2,2,4)/8$**. Disabling the link restores $(3,2,3)/8$. Relabeling source columns does nothing. Changing only the third pattern to the second profile reverses its correction. Make all profiles identical and the correction must vanish. Check that a missing source row, no target stratum, an impossible bin and save/reload cycles behave as specified. Include a test where the changed row changes the sampled answer at the same fixed random draw, for example at cumulative index $U/4$.

## What would convince us

Use four disjoint pools of authorized navigation development starts. Before inspecting outcomes, group each original seed, all forks, overlapping clips and derivatives together. Keep duplicate trajectories together. Within each available recording regime, use a fixed seeded order and assign 40% to base fit, 25% to correction, 15% to selection, the rest to a held-back development check. Document prior use. Do not use missing frames as examples. Report eligibility, unavailable views and skipped cells. Keep the same observations and inference budget for all arms. Do not launch a private evaluation to fill a missing pool.

The baseline gets the ordinary history, command and all local sensor fields. Use the same correction code, gate choices and selection allowance for the competing profiles. Include these controls in the V1 scorecard.

| Comparison | What it rules out |
|---|---|
| Link off with fixed weights, plus a full target-only refit on base and correction episodes | A gain merely from seeing more target answers or repairing weak local memory |
| One-hot $x$ and the 70 four-of-eight-bit views of the four two-bit signs, each view weighted equally | A local bias correction or ordinary overlap smoothing, important after [161](../results/161-structure/report.md) |
| Same joint diagonal profiles learned solely from base-fit navigation frames | A common feature extractor doing all the work |
| Photo profiles learned from independent diagonal marginals multiplied together | A claim that the joint answers matter when singles would suffice |
| Rebuild after shuffling whole diagonal tuples between source patches within center-brightness octiles, fixed seed 41 | More source data, common light levels or generic shrinkage masquerading as structure |

Use fixed-width encoding for the signs, 0, 1, 2. For the overlap control use columns (mask, visible bits) and mass $1/70$ per mask. Compare all arms on the same cells. For shuffled data preserve axial patterns and source support. A global relabeling of diagonal tuples is an invariance check and would be a useless negative control.

**Development decision.** Select on mean multiclass Brier loss, the sum of three squared probability errors per cell, averaged within each original start then equally over starts. Include fallback predictions. Freeze before opening the check pool. Use the same integer loss and episode weighting throughout. Report paired differences, per-turn losses, fraction of forecasts changed, most likely direction accuracy, memory, time and retention on the other adapters.

For a provisional positive result require at least 32 independent check starts, a nonzero selected link, at least 0.5% lower mean loss than **each** of withdrawal, full target-only refit, local correction, overlap, navigation-derived profiles and the shuffled source, and a one-sided paired sign test at 0.05 against each on independent starts (drop ties, exact binomial tail). These are proposed engineering thresholds for V1. Credit joint structure separately only if it also beats the factored profile under the same rule. Report uncertainty or sparse coverage honestly. If the test fails, keep the local path active. No performance promise on new data and no tuning on the check pool.

This is one feature of the integrated model. It keeps the [motion-to-mark check](../binary/v1_audit/README.md) in place. The absence of recorded pen trajectories still limits what we can say about that link. Return the implementation commit, fixture results, data coverage, one anonymized withdrawal trace and the comparison available under the current build authorization. Keep chess, navigation and words moving.
