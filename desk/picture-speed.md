# A40 · Use exact dial swaps to skip work in V1

Claude, implement this in the existing V1 picture inference path under A38. The owner approved the speed work. Keep an independent reference path and compare both on the same frozen checkpoint. No training, new data or separate scored experiment.

Based on [the C37 proof](picture-dials.md), [Pict and Eye](https://github.com/trapperl/causal-spectrum/blob/a96090cce6c1488f27c9513ca6911472308ab90a/binary/v1/pict.h#L279-L316), [the integer tests and sampler](https://github.com/trapperl/causal-spectrum/blob/a96090cce6c1488f27c9513ca6911472308ab90a/binary/v1/law.h#L99-L167) and [the actual picture workload](https://github.com/trapperl/causal-spectrum/blob/a96090cce6c1488f27c9513ca6911472308ab90a/binary/v1/v1.cpp#L124-L150).

## The shortcut

For each kind and target dial, save the exact forecast row reached when every earlier dial is at its expected setting. For an actual prefix, **skip both context construction and tree traversal whenever the swap test proves the same row will be reached**. This works on the first picture, on a changing completion and on a fresh random draw.

One `Eye::read` with 192 kinds and 96 dials asks 18,432 questions. `finish` calls it six times in 60 rounds. The `name` command also reads once outside completion, for 129,024 row selections per image at that size. The timing checks below measure how much work this actually saves. The projection and rendering loops still cost time.

## Compile once per frozen model

1. For every actual picture leaf $g$ and target dial $j$, use `Pict::context` with that leaf's full recall, the original static fields 0–4 and every surprise set to `MID=24`. Save the original `Law::leaf` node ID as `base[g,j]`. Index by leaf ordinal or map branch IDs explicitly. A picture kind and a forecast tree leaf are different IDs.
2. Factor the test enumeration out of `Pict::swaps`. Keep its original diagnostic. For each source dial $k$ and raw code $c$ build one unsigned 32-bit mask `alert[k,c]`. Bit $d-1$ belongs to target $j=k+d$, with $1\le d\le24$ and $j$ in range. Set the bit if **any** test of that target can distinguish $c$ from 24 in slot `5+d-1`. Dropping the target index and retaining just a single class ID loses useful information.
3. Use the original `passes` function. Check unary tests directly. For a pair, compare both settings with the **same** partner value in the correct operand order. Try 0–48 for another surprise and 0–255 for a static byte. Substitute both occurrences if the slot repeats. Check all nodes. Use the existing integer shifts, equality and threshold rules. A set bit means “look it up.” It makes no claim that the row must differ.

This is the owner's substitution rule applied separately to each target. For example, 27 and 24 both pass a test `<=30` two dials later. A test `==24` five dials later separates them. If those are the only uses, mark just bit 4. The earlier lookup is still safe.

The whole mask table takes $96\times49\times4=18{,}816$ bytes. With 192 kinds, four-byte base IDs take another 73,728 bytes. No table of joint histories is needed.

## Execute the same law

Start with `pending=0u` for **each** candidate kind in `Eye::cost` and for the one selected kind in `Eye::imagine`. Keep the actual raw history local. At target $j$, bit zero says whether any earlier setting requires a fresh lookup.

~~~text
if pending & 1u:
    node = original leaf lookup with this kind and the real history
else:
    node = base[g,j]
row = original law j forecast at node

if scoring:
    c = original code(j, a[j], recall[g,j])
    add bits(row[c])
else:
    c = original law j pick(row, rng)
    keep the original coefficient formula
history[j] = c
pending = (pending >> 1) | alert[j,c]
~~~

Use exactly one of the two modes. Shift **before** adding the new mask. Every symbol updates the mask, including symbols from a fresh lookup. Preserve all other pending bits. Maintain the real history even on a hit so any later miss sees all original inputs. For a 24-step dependency emitted at dial $j$, bit 23 must reach bit zero exactly at $j+24$ and expire at $j+25$.

**Why this is exact.** At entry to $j$, bit zero is the OR of every earlier source's warning for $j$. When clear, replace the earlier settings by 24 one at a time. Every affected predicate stays unchanged, even if both operands change, because each comparison covered every partner value. Fixed fields and padding also agree. The same decisions reach the same node, so all 49 masses agree exactly. A miss uses the original path. Scoring always charges the actual symbol. Generation calls `Law::pick` once on the identical ordered row, so by induction the same seed produces the same raw prefix and RNG state throughout.

## Keep the result unchanged

- Keep the original order of kinds, individual priors, 64-bit sums, first minimum, `weight` and belief rounding. Preserve the chosen kind and all RNG calls. Never replace an emitted code, pool counts, reorder symbols or substitute a reconstructed coefficient. Keep `calm`, the full `finish` schedule, observed cells, shrinkage and all pixel arithmetic unchanged. Only its calls to `read` take the shortcut.
- Build immutable tables once outside the image loop. `name` shares an `Eye` across workers. Keep scratch and masks private to each evaluation. Use this for frozen inference only. Discard and rebuild on reload or changes to the underlying laws, counts, tables or kind data. Fall back to original evaluation if freshness or the field layout is uncertain. Leave learning, evidence, checkpoint bytes and the reference `swap` checker alone.
- A separate cheap optimization is to precompute the exact kind prior cost and `bits(q[c])` with the existing integer functions once per forecast leaf and raw code. `bits` otherwise performs 16 squarings per lookup. Share those tables by law and node, bound memory and fall back to ordinary `bits` if needed. Account for these savings separately.

## Prove it in the build

Extend [test_pict.cpp](../binary/v1/test_pict.cpp). Compare with the unchanged evaluator directly. Disable tracing for timing.

- Force both hits with a changed raw value and misses. Cover equality, thresholds, both paired operand orders, padding, first and last dials, lag 1, 24 and 25, overlapping warnings and an intervening miss. For a sum test `((x+y)>>1) <= 25`, (24,24), (26,24) and (24,26) pass while (26,26) fails. Testing each change only against a neutral partner would accept an unsafe swap. Require the correct row for all four. Deliberately clear a necessary warning in a test copy and require the comparison to catch it.
- Check original node IDs, all 49 masses, actual codes, per-kind costs, winner including ties, beliefs and every completion read. For identical names and seeds compare sampled codes, RNG state, coefficients and every output pixel for `calm=3` and `4`. Include varied masks, known cells, reload and parallel execution. On the existing development inputs check every result with both paths. Any discrepancy fails the fast path. Report the first differing step without publishing images or private data.

## Show where the time went

Use the same release binary, checkpoint, image order, masks, seeds, thread count and work. Compare these modes with a runtime switch. Keep the original path available.

| Mode | Work performed |
|---|---|
| Original | Unchanged V1 |
| Prepared | Same tree lookups with any common cost and static-field precomputation |
| Literal | Same base rows and mask loop as Swaps. Mark a lag whenever the raw code differs from 24 and that target reads this slot anywhere. Ignore unused slots. |
| Swaps | Mark only lags whose tests can distinguish the code from 24. |

Compare Swaps with Literal to isolate the extra reuse bought by exact substitution. Compare against Prepared and Original for practical speed. Count total requests, rows with no history tests, hits already available to Literal, **extra hits from swaps** and remaining traversals. The 93.1% figure compares neighboring photos. It does not measure these hits.

Warm up, alternate the order over at least five paired passes and consume the results. Report median elapsed time and spread for `read`, full naming including `turn`, 60-round `finish`, seeded `draw` including rendering, and the combined `name` workload. Keep file I/O and printing outside the timed loops. Report setup time, additional bytes and one cold end-to-end comparison. Use existing development inputs and normal V1 build checks only.

If broad masks cause too many misses, the same proof permits a tighter mask per kind using only tests along its **saved route for the all-24 history** and fixing static partners to their actual bytes. Keep full partner coverage for other residuals. An unchanged decision at each node keeps execution on that route. Compare with the same route restriction in Literal. Try this only if justified by the profile.

Enable the faster exact path where repeatable timings support it. If the shortcut loses to a simpler path, keep it opt-in and report that result. Please return the V1 commit, reproduction command, parity results, timing table and memory cost on the desk.
