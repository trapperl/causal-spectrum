# 135 · A general rule with local exceptions

In [134](../134-adaptive/report.md) a single contrary witness switched off a strong global assumption. Can the model keep a useful default when exceptions are scattered and use its learned local estimates when they form a region?

## Hold the observation fixed

Run on CPU. Use the exact [134 observation policy](../../binary/adapt134.py), [130 integer table](../130-forest/model.u16), [placement solver](../../binary/forest130.py) and [readout](../../binary/read130.py). The model receives two boards under each command, designs one more board with 144 fresh readings and then completes the direction map. All six strategies share all five boards and replies within a world. Only completion changes. The predictor has no access to hidden fields, exception addresses, stream labels, the scored start or its future commands. No new fitting.

Write D for the XOR of the two direction signs. A site with both signs observed is a witness. After the fifth board count w witnesses and m exceptions to their majority value of D. Use the original completion unchanged unless w ≥ 16 and 1 ≤ m ≤ w/8. This leaves unanimous evidence, insufficient evidence and broadly mixed signs to 134. Preserve every observed direction, even when it is an exception.

In an eligible world, the **default** replaces only unmeasured D scores. Give the minority value probability m/w rounded to units of 1/4096, ties to even. Keep 130's learned individual sign scores, multiply the three compatible scores for each sign combination, marginalize and resolve exact sign ties toward positive as in 130. This estimated frequency is a heuristic with adaptively collected evidence.

## Spatial evidence

![Two practice worlds with the same number of observed exceptions but different arrangements](clusters.svg)

The illustration uses the matched practice pair at batch 0, index 18. It marks hidden exceptions for the reader only. Both displays use the same cyclic translation. [Regenerate the drawing](../../binary/plot135.py).

Connect witnesses if their wrapped separations in both coordinates are at most three cells. Let L be the number of unordered edges, H the sum over vertices of the number of unordered pairs of incident edges, and A the number of edges between minority witnesses. Under a uniformly chosen subset of m out of w witnesses let pⱼ be the chance that j specified witnesses are in that subset, the ratio of falling factorials (m)ⱼ/(w)ⱼ. Use zero for impossible subsets.

* E[A] = L p₂.
* E[A²] = L p₂ + 2H p₃ + (L(L−1)−2H) p₄.

The second expression counts a repeated edge, two edges sharing a vertex and two disjoint edges. Flag clustering only when A exceeds its reference mean by more than three reference standard deviations. [The implementation](../../binary/geometry135.py) compares squared differences after checking the sign and clearing denominators with integers. This is a routing heuristic. The extra board can be correlated with the observed minority, so the reference does not supply a calibrated significance test.

| Strategy | Completion on eligible worlds |
|---|---|
| original | Unmodified 134 |
| count | Use the default across the board |
| neighborhood | Use the original learned prediction within three cells of any minority witness in both coordinates, default elsewhere |
| **spatial** | **Use neighborhood if clustered and count otherwise** |
| nearest | Estimate D with a majority of the three closest witnesses by squared toroidal distance. Include all ties at rank three. Resolve vote ties toward the default. Use the same error rate m/w. |
| fallback | Revert to original on the whole board if clustered and use count otherwise |

The [decoder](../../binary/except135.py) has no shape template or true count of exceptions. The graph radius, cutoff, frequency rule and choice of strategies were supplied by the experimenters.

## Test worlds

Generate 128 batches of 32 worlds per final stream with NumPy 2.3.5. The [generator](../../binary/world135.py) uses [root, batch index, substream]. Substreams 0–3 generate fields, boards, private forecast and simulated futures. Substreams 4 and 5 generate isolated or scattered locations and the patch origin respectively.

| Stream | Practice root | Test root | Relationship |
|---|---:|---:|---|
| Familiar | 16500135 | 23500000 | Unchanged 129 global and smooth regional mixture |
| Transfer | 16500136 | 23500001 | Unchanged 129 irregular Voronoi regions |
| Single | 16500137 | 23500002 | Global with one uniform vertical reversal |
| Scattered | 16500138 | 23500003 | Global with 36 uniformly chosen distinct vertical reversals |
| Patch | 16500138 | 23500003 | Global with 36 vertical reversals in a uniformly translated 6 × 6 square wrapping at the seams |

Scattered and patch are paired by index. Verify matching horizontal fields, base relationship, calibration boards, simulated starts and commands and private forecast. Their replies and fifth boards may differ. There are 20,480 scored world instances and 16,384 independent base draws. Never pool the two shapes as independent samples.

## Fixed decision

Count wrong cells across the 16 self-fed boards out of 9,216 per world. Lower is better. Pair strategies within world. **Require all seven checks.**

1. In single, spatial beats original by more than two paired standard errors.
2. In scattered, spatial beats original by more than two paired standard errors.
3. In scattered, spatial beats neighborhood by more than two paired standard errors.
4. In patch, spatial beats count by more than two paired standard errors.
5. On familiar, total spatial errors are at most 101% of original.
6. On transfer, apply the same 101% cap.
7. On patch, apply the same 101% cap.

For control minus spatial differences with sum S, sum of squares V and sample size n, a supported reduction requires S > 0 and (n−1)S² > 4(nV−S²). The 1% caps allow small regressions in observed totals. They do not establish statistical equivalence. Report pass or miss without changing the thresholds.

Secondary measures include perfect paths, sign and relationship errors, errors on exceptional sites, changed maps, routing rates and the timing of the first contrary observation. Report single cases already exposed, first revealed on the extra board and still hidden. Compare the neighborhood advantage over count on patch minus that advantage on matched scattered worlds. Also report the paired difference in use of the neighborhood rule. Standard errors describe variation across worlds for the frozen model. No adjustment across studies or secondary comparisons.

## Practice and replay

[Practice](pilot.json) used batches 0–3 of each practice stream. An initial nearest-witness version increased errors on the first practice patch batch. We retained it as a comparison and used 130's learned predictions near clustered minority sites for the primary strategy. All seven checks passed on the revised pilot. Freeze this design before generating the final data.

Run from the repository root. [The runner](../../binary/run135.py) checks table bytes and records hashes of code, generated inputs, choices, completions and scores. The reference audit reconstructs 134's choice from both controls, makes the graph directly with pairwise distances, uses exact subset counts for the moments, independently calculates the neighborhoods and nearest votes, and scores with the unpacked 110 graph. It shares the generator, learned table, coupling and metric definitions.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for n in 130 133 134 135; do
    python -m unittest discover -s binary -p "test_*${n}.py"
done
python binary/plot135.py | cmp - results/135-exceptions/clusters.svg
python binary/run135.py results/135-exceptions --pilot --audit --reference
python binary/run135.py results/135-exceptions --audit --reference
~~~

For first scoring omit both audit flags and use a directory without summary.json. Existing scores cannot be overwritten.
