# C37 · What the picture dials preserve

Astra's review of [pict.h at 24e5dcb](https://github.com/trapperl/causal-spectrum/blob/24e5dcb7bd3070541bd704a993ef41d65eee3175/binary/v1/pict.h) against [the original theorem](../docs/context.md) and [V1, section D](world-model-v1.md#d-separate-useful-prediction-from-safe-substitution). Static review only.

**Keep the light/dark construction. Apply the exact swap test to what a setting does in context.** Rounding and kind membership both suggest candidates. Neither certifies a swap. The current picture path learns directions and kinds. It has no certificate for picture swaps yet.

## What the operator measures

Each of the $D=1024$ positions has its **own** light and dark columns. For $N$ training rows including mirrors, $F=127$ and $x_{ij}=\lfloor\mathrm{byte}_{ij}/2\rfloor$, put

$$
M_{i,(j,+)}=x_{ij},\qquad M_{i,(j,-)}=F-x_{ij}.
$$

Each row sums to $DF$. From an image, pick a position uniformly, choose light or dark in proportion to its weight there, then draw an image in proportion to that same column. This is precisely the weighted shared-context walk. The 127 units encode intensity. They give no extra independent observations. The supplied grid gives alignment. The walk can find shared background or illumination as readily as an animal feature.

Write $T=NF$, $m_j=\sum_i x_{ij}$ and $\delta_{ij}=x_{ij}-m_j/N$. Expanding each pair of columns gives

$$
W_{ih}=\left(D_r^{-1} M D_c^{-1} M^\top\right)_{ih}
=\frac1N+\frac ND\sum_{j:\,0<m_j<T}
\frac{\delta_{ij}\delta_{hj}}{m_j(T-m_j)}.
$$

Drop empty columns. Constant cells contribute only to the constant term.

There is a precise interpretation of the two `+1` terms in [`tune`](https://github.com/trapperl/causal-spectrum/blob/24e5dcb7bd3070541bd704a993ef41d65eee3175/binary/v1/pict.h#L87-L153). Before integer rounding, the centered training matrix is

$$
Z_{ij}=\frac{8T\delta_{ij}}{\sqrt{(m_j+1)(T-m_j+1)}}.
$$

Multiply the counts by $N$ and add one unit to every entry, giving $M'=NM+\mathbf{1}$ with an all-ones matrix of the same shape. Its light column sum is $N(m_j+1)$ and its centered light value is $N\delta_{ij}$. Hence

$$
W(M')_{ih}=\frac1N+\frac{N}{64DT^2}(ZZ^\top)_{ih}.
$$

This explains why the smaller cell matrix $Z^\top Z$ works. Multiplying a positive-mode direction by $Z$ gives a nonconstant image mode, scaled by its singular value. The dial scores retain that scale, so they are unwhitened. Integer means, roots, shifts, matrix rescaling and 60 rounds of iteration make this approximate. Call them **96 approximate leading components of the smoothed walk**. There is no convergence or rank check. The full positive spectrum would distinguish every different seven-bit image here. Truncation can erase distinctions.

`halves` and `kinds` use a second construction inside each supplied name. They bucket up to 48 dials at two offsets, divide by bucket count plus eight, recenter and iterate 24 times. The split budget is global across names. Describe this as a related regularized split, with 192 leaves targeted overall.

## Where to put the exact test

Start with **predicting the remaining dials** at a frozen checkpoint. Fix kind $g$ and position $k$. [`code`](https://github.com/trapperl/causal-spectrum/blob/24e5dcb7bd3070541bd704a993ef41d65eee3175/binary/v1/pict.h#L279-L288) is a clipped deviation from that kind's recall, with 49 values. Compare two codes **after** paying for the current symbol. Keep its own code, mass, original coefficient and source evidence.

1. For each later dial $j$ through $\min(k+24,95)$, inspect the tests reading slot `x[5 + (j-k-1)]`. Field `x[3]` holds the previous expectation, so changing an observed code does not change it.
2. For each candidate code record the truth bits of [`passes`](https://github.com/trapperl/causal-spectrum/blob/24e5dcb7bd3070541bd704a993ef41d65eee3175/binary/v1/law.h#L99-L109) in those tests. Unary tests cost one bit each. For a paired test fix the other field if known, otherwise try its 49 possible residual values. Substitute in the correct operand and keep the actual integer shifts.
3. Group by identical bit strings. With the rest of the prefix held fixed, every later tree follows the same path for the same intervening symbols. Induct on the next symbol until the slot expires. The entire remaining distribution agrees without enumerating $49^{24}$ histories. This is a sufficient test. A differing bit could be unreachable or lead to equal forecasts. Save a reachable output difference as a witness, otherwise leave the pair unresolved.

**The last dial illustrates the boundary.** All its values have the same empty future. Changing its value can still change the drawing. [`imagine`](https://github.com/trapperl/causal-spectrum/blob/24e5dcb7bd3070541bd704a993ef41d65eee3175/binary/v1/pict.h#L403-L449) uses `recall[g,k] + (code - 24) * unit(k)`. Even two measured coefficients with the same code can differ in `show` or `finish`. With recall zero and unit 100, both 0 and 32 encode as 24. A cell with pattern weight $2^{14}$, `worth=256`, `mean=64*16` and zero other contributions renders them as 64 and 66. Keep the decoder inputs and the original spelling. Reuse only the certified prediction.

**For kinds**, a cheap sufficient test for sharing computation is equal name, identical full recall vectors and identical `context` fields 0–4 at every dial. That preserves each conditional lookup for any common prefix. Keep individual counts, leaf order and identities. `read` sums weights by name but `finish` uses the single best leaf's recall. Pooling two otherwise identical leaves of weight 2 can turn a loss against 3 into a win at 4.

For a broader swap, specify the allowed queries, masks and outputs first. Require equal legal choices and equal joint mass on each output and successor role for every permitted context, working backward to the present. Compare unrounded probabilities by integer cross-products. Matching fixed-point `q` rows alone certifies at most the rounded computation. Invalidate dependent certificates on updates. Report reused forecasts separately from proven visual substitutions. Missing evidence on real photos leaves the physical claim open, even if two routes in the saved model agree exactly.

## Code issues worth fixing in V1

These are possible failures from reading the source. I have no evidence they occurred on the development photos.

- **Range.** At $N=19{,}398$, one value of 127 in an otherwise black column gives `worth=17758` and `z=140954`. Training narrows to signed 16 bits while `look` uses 32. With 32 bright values together in a 128-row block, each is 24,989 and their squares alone total 19,982,403,872. That overflows `int32_t u` before the wide sum. Store `z` in 32 bits and widen **before** multiplying and accumulating in 64 bits. Replace signed left shifts of potentially negative values in `tune` and `halves` with widened multiplication for C++17.
- **Empty kind.** Identical bucket rows center to zero. The strict `> cut` sends every row to one child, yet `kinds` installs both. `Eye::cost` then calls `lg(0)` on the empty leaf. Check both sizes first, mark an unsplittable leaf terminal and count only successful splits.
