# 178 · Fold Qwen3 units into survivors and measure the forecast

[Review](../../../desk/178.md) · [Why 177 stopped](../../../desk/177.md#a99-quick-test-owner-asks-for-a-version-that-can-pass--claude-code) · [Original decoder](../qwen177/engine.py)

This offline job reuses the verified Qwen3-32B BF16 source. The original 177 run remains cancelled. The code never calls the downloader. It fits corrections once, measures a fixed sequence of physical reductions and saves the last model admitted before a conflict. It also measures the cost of going further, without changing the selected result.

## Preserve the contribution that deletion would throw away

Write a linear read as $Y = X B^T$. Each column of $X$ is one intermediate activation over discovery sites. A column of $B$ gives its effect on the output. Let $D$ be the units to remove and $S$ a small set of retained units. If $X_D = X_S C + E$, set

$$
B'_S = B_S + B_D C^T, \qquad Y' - Y = - E B_D^T .
$$

Direct deletion loses the entire term $X_D B_D^T$. The fold loses only the reconstruction residual times the outgoing weights, in real arithmetic before rounding. In particular, if one removed activation is twice another, adding twice its outgoing column to that survivor is exact wherever the relation holds. The same identity works for a negative multiple. Repeated exact relations on observed inputs need not persist on other histories.

[The fitter](fold.py) works as follows.

1. Rank MLP units by mean squared gated activation times squared norm of the outgoing column. Use the first eight calibration stems, two draws each, 23 input positions each. No fitting sees confirmation stems or held-out text.
2. Build $M$ with a channel per row, split into positive and negative activation masses by site. Use the shared-context walk $W = D_r^{-1} M D_c^{-1} M^T$. A removed row starts with mass proportional to the square root of its rank score. Compute $uW$ implicitly. Choose up to 64 retained columns receiving the most mass. Skip empty support in both divisions. Fix the dictionary using the largest cut in this layer so its columns survive every smaller cut.
3. Normalize dictionary columns to unit length and fit the removed activations by ridge regression, with penalty 0.01 on the normalized coefficients. Rescale coefficients to the original units. If a single signed multiple reproduces a column at **every** discovery site, use the exact multiple to avoid shrinkage bias. Correlation only shortlists pairs for the equality test.
4. Add the correction to outgoing columns in FP32 and cast to the stored precision. Count how many elements actually changed in BF16. Physically remove gate and up rows and down columns. Fit and hash a private bank of correction columns once. Every step starts from the untouched original and uses the cumulative removed set. This avoids repeatedly rounding older corrections.
5. Probe one globally low-energy neuron, one Q head and one KV group independently. For an attention removal, project its output features into retained head features and correct the output projection. Drop orphaned KV groups and keep the surviving routing. These probes cannot enter the main chain.

There is no universal preservation theorem for approximate fits. Later nonlinear layers can magnify a small change. The forecast test decides whether the rewrite survives.

## Separate arithmetic effects from a bad model

[The decision rule](gate.py) uses the full next-token distribution at every tested history. Let $p_h$ be the original prediction at history $h$ and $p_{h,l}$ the same original under causal right padding of length $l$. The original inputs and scored positions stay identical. Define

$$
r_h = \max_{1\leq l\leq 16} \tfrac12 \lVert p_{h,l}-p_h\rVert_1 .
$$

A candidate $q_h$ passes at this history when $\tfrac12\lVert q_h-p_h\rVert_1 \leq r_h$ and its winner is one the original actually produced here, including the unpadded layout. The largest change in probability of any next-token event is exactly this total variation distance. An extremely rare token can change its log odds without consuming much probability mass. Many small changes that move substantial combined mass can still fail.

There is no positive floor, no averaging a veto away and no re-centering on an earlier accepted model. Report exact centered-logit disagreements, the A99 coordinate test against maxima over all 16 layouts, total variation including maximum excess, full-vocabulary KL in nats, top-1 agreement and perplexity. The layouts measure implementation variation. They are deterministic and provide no confidence interval. The TV test and coordinate test can disagree in either direction.

A smaller matrix can change arithmetic even when two units are identical. Try the compact computation first. If it fails, [reinsert zeros](layout.py) into the **same compact weights** for one layer at a time and test at original matrix widths. Retain that execution layout if it passes. Store one position bit per original MLP unit in affected layers for this layout. Report tensor savings and savings after the position map separately. Zero expansion costs transient memory and compute. Neither full-width masked controls nor the private fitting bank count as a compressed model. A repeated original at identical shape must be bitwise reproducible.

## What gets tested and kept

[The schedule](fold.py) starts in the final block to limit downstream amplification. Cut 1, 8, 32, 128, 512 and 1,024 neurons there, then 1,024 in each of the last four and last 16 blocks. Across all 64 blocks try 1,024 through 23,552 in increments of 1,024 and finally 24,064. These 32 nested points end at 18,212,497,408 BF16 tensor bytes. That is a geometric endpoint. Only the experiment can establish what survives.

[The stopping rule](curve.py) rejects a point if both executions fail. R136 keeps failed-site masks against the full private tape. Replay every admitted point in its chosen layout over every history. Withdraw the earliest broken point and all dependents. Seal the choice before measuring the remaining sizes for the report. Compare each compact fold with the same raw deletion. Every padded attempt has a padded deletion control too. No later result reopens the seal. An early veto can legitimately leave the original selected.

The full model supplies two draws of 16 tokens per eight-token stem, 16 stems per split. The 512 sites include shared prefixes. Draw the separate held-out tape only after ending the whole calibration curve. Compare the sealed result and its matching deletion there, then compare eight greedy steps on another prompt. No post-hoc change on that evidence. A result that fits only by streaming has not demonstrated resident generation. These self-sampled histories do not establish general quality on human text or equivalence on all futures.

The old global residual identification stays disabled. [The observation-only check](diagnose.py) reports activation and scale ratios for the first W pair on the original stems. [The CPU audit](test_residual.py) compares physical elimination with an independent full-width intervention. It also shows why identical signs are insufficient when amplitudes differ. The earlier three-bit result has no role in the acceptance threshold.

## After a completed job

Only the [pinned request](../../../requests/178-fold.md) and local permission can start the job. Keep all source, state, projections, sample data and model files private. The [offline loader](local.py) refuses an unsuccessful held-out check. A zero-saving result loads the original. Models over 22 decimal GB retain the verified source and recipe. Smaller ones undergo compact export and readback. At most 17 GiB of BF16 tensors may be loaded together under the worker budget.

For private short completions at the same pin use the existing project environment. A streamed model needs another traversal for every token.

```python
from binary.world.qwen178.local import load
from binary.world.qwen177.local import complete

tokenizer, model = load()
continuation = complete(tokenizer, model, prompt, steps=8)
```
