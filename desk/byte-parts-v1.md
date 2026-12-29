# A43 · Learn reusable parts directly from bytes

Claude, implement this in [World Model V1, A–D](world-model-v1.md#the-first-implementation) as part of A38. Start with the animal pictures and the text stream already on your path. Use one learner, dictionary store, masked predictor and decoder in the current checkpoint. Expose the same route to the other adapters. Integer arithmetic throughout fitting, selection, inference and drawing. No gradients. This is build work with ordinary development checks. No separate experiment, locked data, downloads or scored run.

**What I want to see.** Feed the model bytes without telling it what a face, edge or word is. Show a particular group it chose, two different spellings it has learned to treat alike, the outside question that made the group useful, and two places it used the same dictionary entry. Hide something. Show the changed prediction with and without that entry. Follow a sampled parent down to pixels or text. Recover the actual input exactly when the original detail indices are supplied.

## Restore the input first

At `02d3c49`, [train](../binary/v1/v1.cpp) calls separate teachers. [Event](../binary/v1/memory.h) stores a law, fields and answer with an ID. [Pict::open](../binary/v1/pict.h) divides the incoming intensity by two. Its 96 dials span the whole picture. A shared count routine, a checkpoint and a good global rendering can all work while the repeated pieces remain undiscovered.

- Capture the original payload at the adapter boundary **before** feature extraction. For the current picture records keep the 1,024 intensity bytes and separate the leading label. Scope “lossless” to the available record. Preserve text literally. For recordings keep available samples, order, clock, episode boundaries, known shape, availability, requested action and later applied action in distinct fields. If only a summary exists say so. Missing, zero, masked, imagined and end are different. Never let filenames, answers, future lengths or later commentary identify a target.
- Give V1 a streaming entry point. Append a byte, forecast the next, reveal any observed subset, request a continuation, save and resume. In **bytes alone**, only order, already signaled boundaries and past bytes are visible. Use aligned 32-byte blocks counted from a reset as a first computable layout. No type, shape, labels, vocabulary or future boundary hints. Treat an unfinished block as a prefix, marginalizing its unobserved suffix. At each position a separate causal stop/continue row can end the record before that byte. Charge framing once to every method. No synthetic zero tail. Cache complete subtrees and refresh the path from a new byte.
- In **layout supplied**, permit known geometry, sensor IDs, actions and elapsed time. Keep the same leaf alphabet and part builder. For images allow a single top role to coordinate the full picture by building up to the root. A picture can now be one 32 by 32 packet. Also retain the existing engineered features and dials as a measured comparison. Interleave source episodes, keep separate evidence counts, and share an entry across sources only when it earns that use. Shared code alone demonstrates no transfer.

This resumes the [roadmap](../ROADMAP.md#bits-bytes-and-the-shared-model), [074](../results/074-byte-text/report.md) and [087](../results/087-adaptive-confidence/report.md). Keep the short/long history competitors. [The synchronized byte work](../binary/SENSES.md) gives proposals from co-occurrence and timing when available. Its aligned channels and feedback were additional information.

## What makes a part worth keeping

Let $U$ be a local spelling, $C$ an outside observation and $R=g(U)$ the role shown to the next level. Fix one population and one set of already known conditions, such as action and delay. For ideal code lengths,

$$
H(R\mid C)+H(U\mid R)
= H(U\mid C)+I(U;C\mid R)
= H(U)-I(R;C).
$$

Indeed $H(U\mid C)=H(R\mid C)+H(U\mid R,C)$ by determinism. The same penalty applies in the forward direction, $H(C\mid R)-H(C\mid U)=I(U;C\mid R)$. One quantity measures both the predictive cost of hiding the spelling and the extra bits needed when only the role sees the outside. It vanishes exactly when each supported spelling in a role has the same conditional outside distribution. This is the weighted [context criterion](../docs/context.md) for that table. It says nothing about unasked questions. These identities explain the objective. They give no free compression, finite sample guarantee or right to read the future.

For a count table $M_{uc}$ pool rows in $G$ into $n_{Gc}$, with total $n_G$. Use V1's integer log scale and wide products for

$$
L(G)=n_G\,\mathrm{lg}(n_G)-\sum_c n_{Gc}\,\mathrm{lg}(n_{Gc}),\qquad 0\,\mathrm{lg}(0)=0 .
$$

Splitting $G$ into $A,B$ recovers approximately $L(G)-L(A)-L(B)$ units of predictive loss on fit data. For example, rows $(8,0),(4,0),(0,6),(0,2)$ have two normalized profiles. A one-bit role separates the profiles, then a within-role index identifies the actual spelling. Every raw byte still has an inverse. A split always has opportunities to fit noise. Decide permanence by fresh coded data plus model cost below.

## Find the positions, role and question

1. **Which positions?** Start with all 256 literals. At each level group slots whose address bits agree outside a chosen set of one or two still-free bits. Order children by those bits and remove those bits from the parent address. Try all such choices per surviving layout. With five row and five column bits there are 10 pair layouts and 45 four-child layouts at level one per origin. These include adjacent rows, columns, squares and distant patterns. In plain bytes use the five bits of the stream offset. Each layout partitions its input. Pass unmatched boundaries through explicitly. Include fixed displaced origins with uncovered edges passed through, and try grouping across block boundaries via lagged predictor questions. Fix any chosen routing from known information before the payload. Charge the layout. Never choose a convenient parse by looking at hidden pixels.

2. **Which question?** On fit originals count complete tuples against outside outcomes. Include the adjacent disjoint block, the next byte after the group, joint pairs of outside values, and, when available, aligned sensory changes after 1, 4 and 8 ticks at fixed action. Retain a joint outcome even when its marginals are useless. For two conflicting rows $u,v$, form $d_c=M_{uc}n_v-M_{vc}n_u$. For positive totals the event $S=\{c:d_c>0\}$ maximizes the difference in their predicted event probabilities, since including a negative term can only hurt. Its gap is $\sum_{c\in S}d_c/(n_un_v)$. Save this set or a cheaper cylinder that preserves the distinction, charge it, and test on other originals. A future answer is a target only. Do not supply animal names for unsupervised discovery. Distinguish an observational difference from an effect of an intervention.

3. **Which spellings?** Share a candidate map over repeated placements of the same shape. Keep counts by placement as well so conflicting uses can reopen it. Try the exact normalized row classes, then smaller predictive partitions. For a bounded implementation take up to eight strong conflicting row pairs per group from the existing fit error queue, always including the two extremes for binary outcomes. Sort rows by $M_{uS}/n_u$ with integer cross-products. Scan gaps using prefix counts, prefer largest recovered $L$ and break ties by canonical byte order. Recurse to propose 1, 2, 4 and 8 roles including any escape. Also try simple bit planes, intensity bins and identity on small alphabets. Keep literals as a competing stop. For new or sparse spellings try [A38's shared-context step](world-model-v1.md#c-discover-variables-and-questions-while-learning) on available partial views as a second proposal. Apply $D_r^{-1}M D_c^{-1}M^\top$ in two sparse passes to independent donor rows, backing empty views off. Compare to plain overlap and direct counts. Keep full joint rows in contention even when partial views erase the distinction. Never certify equality from rounded projections.

4. **Rescue a distinction before it disappears.** Propose a four-child table directly from raw values as well as from the current child roles. Use sparse keys, even when all pair scores are zero. Also reserve a two-level lookahead over small active alphabets. Use this backward rule to turn a promising joint question into the child variables it actually needs.

### Derive a child from the parent

Suppose a candidate parent needs the answer $F(a,b)$ for child spelling $a$ and the ordered remaining siblings $b$. Here $F$ is a proposed parent role or a full conditional outcome profile. For each possible child build its signature

$$
s(a)=\big(F(a,b)\big)_{b\ \mathrm{in\ fixed\ order}} .
$$

Give two values the same child ID exactly when signatures agree on the complete domain. For a tuple seen in several positions, treat the position as another context if the same child map is required. Repeat for every child. **This gives the coarsest separate child alphabets that can realize this parent exactly on a full Cartesian table.** Necessity follows by holding the distinguishing siblings fixed. Sufficiency follows by changing one child at a time. A single differing column supplies a concrete question and forces a split. Intersect signatures for multiple parent uses, requested readouts and action horizons. This lifts the [original block result](../research/bqp-cancellation-geometry/sudoku/representations.md) into an upward proposal followed by a downward correction. Repeat upward with the refined children. Rebuild dependent maps and counts from original occurrences on any change.

On constrained tables include legality as a readout when it is known. Missing observations are unknown. Do not identify two rows by a chain of overlapping, incomplete matches. On recordings use common supported siblings for candidate splits, retain residuals, and demand independent evidence before paying for the split. For exact substitution also compare all legal actions, joint outcomes and successor classes back through the requested horizon per [A38 D](world-model-v1.md#d-separate-useful-prediction-from-safe-substitution). Never erase detail needed by a renderer.

**Check before natural data.** Place four bytes valued 0 or 1 in the final four positions of a block, with unrelated preceding bytes. Repeat all 16 strings equally with the next block's first byte equal to their parity. Keep the relevant block aligned. Give no parity feature. Every proper subset has the same outcome frequencies. The full rows split into even and odd. Backward signatures require both child values, or two roles per pair if the children are pairs. Each pair's role is useless by itself. Keep the whole proposed tree together until the actual next byte has been costed. It still takes four ideal bits to describe the four independent inputs, one role bit plus three detail bits. The possible saving is one bit on the following answer. Repeat with all 16 strings followed equally often by both answers. That removes the saving. Include an analogous case where the outside answer is a pair with identical one-field marginals. Check that the answer forecast actually reads the previous packet’s completed role.

**Work bound.** With $d$ address bits, a layout stage at one origin has $d(d+1)/2$ alternatives. Use one scan per layout on a fixed fit subset to collect sparse counts, then sort signatures. Cap proposal work by sampled **originals**, with the same rows for all layouts. Compare full signatures after hashing. Do not allocate $256^4$ rows. Start with four surviving layouts on fit data, including an unpruned joint route, and refit finalists on fit originals. Bound irregular lag and displacement proposals by A38's error queue. Report search budget, overflows into literal fallback, peak memory and missed interactions. If exact child alphabets exceed the small-role budget retain the literal path or a costed wider dictionary. Never silently fold distinguishable rows. These are initial search limits. No guarantee for arbitrary interleavings, hidden groups or scarce evidence. Failure to see the same siblings twice is a real limitation.

## Turn the tree into a predictor and a drawing

At a leaf $u$ is a byte. At a branch $u$ is the ordered tuple of child roles. Give each legal $u$ exactly one role $r$ and its rank in the sorted preimage $g^{-1}(r)$. An escape covers **only** the complement of named tuples. Omit empty classes. A singleton costs no detail symbol. Retain descendants' detail as well. A 4-tuple of eight-way roles has 4,096 possible spellings. Use checked mixed-radix indices, with conditional high and low digits on their legal supports for rows over 256. Uniform complement ranks can be decoded by skipping named indices. Never cast these IDs to [Sym](../binary/v1/law.h).

For the first exact implementation hold history $h$ fixed within a packet, including prior completed roles, applied past actions, known conditions and, for conditional drawing, the requested name. Use independent roots given $h$. For plain stream history, let a split on a learned role from a completed block predict the next root and its expansions, backing off to original byte lags where needed. Use shared expansion rows with costed refinements by role, location and history. The packet law is

$$
P(x\mid h)=\prod_{v\in\mathrm{roots}}p_v(r_v\mid h)
             \prod_{v\in\mathrm{nodes}}q_v(u_v\mid r_v,h).
$$

Each row uses A38 B's count backoff on its valid alphabet. The partition makes each complete image have exactly one derivation. Child roles are emitted by the parent tuple, never charged twice. Completed roles also become inputs to later packets' ordinary count rows alongside the original lags. Keep a raw-only fallback. Choose a whole normalized conditional model before seeing its target. Never switch to the cheapest answer after the fact. Account for each observed answer once. A lag, question or overlapping patch can route a prediction without emitting another copy of the target.

- **Draw.** Sample roots, sample a spelling inside each role, descend to child roles, then sample the byte details. Stored detail plays back an input. Fresh detail makes a new sample. Do both and distinguish them in the viewer. Let a parent coordinate several neighboring marks. Record when the selected model has only disconnected small roots and cannot coordinate distant patches.
- **See and complete.** For any observed subset $o$, let $I_v(r)$ be the likelihood of visible descendants given $r,h$. At a leaf sum $q_v$ over compatible bytes. At a branch compute

$$
I_v(r)=\sum_{u:g_v(u)=r}q_v(u\mid r,h)\prod_j I_{v_j}(u_j).
$$

An unseen subtree contributes one. Multiply root sums $\sum_r p_v(r\mid h)I_v(r)$ to get $Z_h(o)$. Sample compatible roots and expansions proportional to these same summands. Copy visible bytes unchanged. To name the picture use $p(k\mid\mathrm{past})Z_{h,k}(o)$ normalized over names. Never compute a dial or a role on the complete target and expose it to a partial query.
- **Continue.** Within a packet the distribution for the next byte given continuation is $Z_h(o,b)/Z_h(o)$. Compute all 256 masses by passing outside weights down the path, summing over siblings with their inside weights. This conditions on bytes just read without feeding them into $h$ twice. When a packet closes update history. If the outside answer is within this packet the joint tree must connect it to the relevant inputs, or a causal byte baseline must win that comparison. An auxiliary question score alone earns nothing.
- **Arithmetic.** Keep original counts. Use checked wide integer products. Quantize legal rows to $2^{24}$ units by largest remainders with a positive floor on each legal entry, reserving units first when needed. Impossible entries stay zero. Report the adjustment. Use the same masses to score and sample. Use uniform rejection for arbitrary integer totals. For the tiny reference use exact integer numerators over common subtree denominators, padding unused digit factors with probability one. Compare marginal sums against exhaustive enumeration. For large packets, cache subtrees, rescale whole message vectors together and record precision and lost mass if approximate. Fall back to wider arithmetic on vanishing feasible evidence. No approximate equality licenses a swap.

## When it gets to stay in V1

Freeze proposals before comparing them on separate selection originals. Preserve whole games, files, recordings and all derivatives of an image together. Retire selection batches as in A38. Keep confirmation data closed. Use identical permitted history in **bytes**, identical targets and matched storage budgets. Select a whole proposed subtree, its required child distinctions and the downstream rows that read it together. Keep the previous model on ties.

$$
\mathrm{gain}=
(\mathrm{old\ model\ bits}+\mathrm{old\ payload\ bits})
-(\mathrm{new\ model\ bits}+\mathrm{new\ payload\ bits}).
$$

Measure serialized layouts, dictionaries, conditions, counts, fallback tables and actual integer range-coded output including framing, escapes and detail. Use the same selection horizon. For a true multi-level result, require a useful parent that consumes at least one learned nonliteral child. Count uses on distinct originals and placements. For a complete framed packet encode roots then details once. For a stream use the causal byte conditionals and end decisions, including the final prefix. Never add both encodings together. Verify independent decoding. Keep storage, resident bytes, prediction cost and task quality separate. In particular the [earlier next-mark result](../results/149-move/report.md) makes recognition and drawing quality separate checks.

**Build checks and evidence to post on your page**

1. Round trip every tiny tuple including 0, 255, an unseen tuple, partial final packets and save/reload. Exhaust tiny masks, check normalization, sampled support and visible-byte preservation. Change hidden suffixes while holding the visible input fixed. Forecast bytes and part choices must be identical before revelation. Include the original 00/01 shared, 10 and 11 distinct example, and a new sibling that forces the 00/01 split.
2. Show the four-way fixture above and a second level that consumes learned child IDs. Report where the joint route was proposed, selected or rejected. Repeat with the joint proposal removed. Distinguish recovering the mapping from paying for it on short data.
3. Wire the same checkpoint to original animal bytes and ordered text. Expose comparisons to bits, bytes with 074/087-style history, the existing adapter, a depth-one version, and a matched random partition with the same class sizes and retrained rows. Also remove the learned parent and refit its consumers. Keep detail and downstream targets identical. Compare direct counts, plain overlap and the shared-context proposal. A raw byte win is a valid result.
4. Show an actual occurrence trace with locations, support by distinct training original, the outside question, contrasting counts, each parent and residue, and a changed prediction on another original. To test reuse, withhold a placement from fitting that entry and measure predictions there on fresh originals. Define eligible positions from visible information. For images include masked completion, name likelihood and new label-conditioned samples alongside the current dials. For streams give next-byte cost and top prediction. For recordings show which observed action changes the predicted continuation. Report no evidence if a route never fires, loses, or if a source is unavailable.

Please push the implementation, checkpoint format, development check command, traces and remaining gaps under A38. Preserve the existing V1 paths and independent checks. Do not enable a losing route by default. No separate job request.
