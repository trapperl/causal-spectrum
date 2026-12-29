# One evolving law over bytes

Let $s_t$ be the available history as represented by the model and $\theta_t$ the learned graph. At each observation, commit

$$
q_t(b)=Q_{\theta_t}(b\mid s_t),\qquad b\in\{0,\ldots,255\}.
$$

Only then reveal the byte, score it, update the graph and advance memory. A hypothetical continuation instead fixes $\theta$ and repeatedly applies the same byte law and state transition. Its joint probability is the product of its conditional probabilities. Supplied action bytes advance the state without being scored as goals. The model never chooses favorable answers on behalf of the environment.

## Which mathematics enters the code

| Source | What it does here | Limit |
|---|---|---|
| [Contextual equivalence](../../docs/context.md) | Exact normalized rows form provisional classes. The two-pass shared-context operator distributes predictive evidence. | A sampled row cannot certify interchangeability in the physical world. |
| [Block discovery](https://github.com/trapperl/quantum-reality-research/blob/0ffe01d55b73566dd00bc090d02b5e3902a0c1e7/research/bqp-cancellation-geometry/sudoku/representations.md) and [counterexamples](https://github.com/trapperl/quantum-reality-research/blob/0ffe01d55b73566dd00bc090d02b5e3902a0c1e7/research/bqp-cancellation-geometry/sudoku/invention.md) | Grow reversible phrases. Compare groups of delayed fields directly. Differences between examples with different answers propose additional products. | A bounded search can miss arbitrary groups. |
| [Joint distinctions and readout closure](../../docs/quantum.md), [original R136](https://github.com/trapperl/quantum-reality-research/blob/2fb3b3c555b766e61b54129cde6bcc0f463c5832/derivations/R136.md) | Preserve joint futures, ordered histories and registers that any active rule can still read. Derive a sufficient classical equivalence below. | This is a classical construction. No claim of simulating the physics. |
| [Prediction over compressed paths](../../research/bqp-cancellation-geometry/sudoku/path_laws.md) and [delayed readout](../../research/bqp-cancellation-geometry/late_readout_proof.md) | Equal terminal forecasts can share computation. Distinct histories keep their own mass, actions and multiplicity. | Exact caching is restricted to a frozen query. |
| [Discovering an outside question](../../desk/157-math.md) and [directional sensitivity](../../docs/quantum.md#r185) | Find the set of outcomes most distinguishing two predictions. Evaluate specific controls and the expected value of observing an answer. | Passive recordings identify conditional forecasts. Causal effects require matched interventions or additional assumptions. |
| [Shared observations](../SOURCES.md) and [adaptive byte history](../ADAPT.md) | Learn actual joint outcomes once. Mix competing predictive descriptions by past predictive success. | Correlated sensors have no independent-vote interpretation. Unknown sensor corruption is unresolved. |

These are the results and analogies used in this implementation. The wider research projects also contain physical models, other proof programs and experiments that are outside this learner.

## Memory and variable discovery

[Parts](parts.h) start with all byte literals. If a suffix lacks an extension, extend the shortest missing suffix after the extension has been observed twice. Both the head and the suffix of a new phrase already exist. Keep the ordered expansion. By induction the entire phrase is recoverable. The state follows the longest available suffix. The dictionary grows with experience. Update the full match, a logarithmic ladder of shorter matches and the shortest missing extension. Phrase compression preserves the spelling of each phrase, not an archive of every past observation.

[The state](state.h) also carries recent bytes and a register $A_k$ for the byte that last followed $k$. A register survives until another such event occurs, independent of elapsed time. Neither the learner nor the tests designate any special byte as the cue.

[Discovery](discover.h) considers recent lags, registers, offsets, ordered groups with sizes up to four and products proposed from conflicting histories. For a candidate $g$ tabulate the outcome $Y$ or shifted outcome $(Y-d)\bmod 256$ against $g$. Compare the empirical conditional description length

$$
\sum_u n_u\log_2 n_u-\sum_{u,b} n_{ub}\log_2 n_{ub}
$$

plus a field and row charge. The code uses integer repeated squaring and a 16-bit fraction. The charge is a fit heuristic, not a measurement of compressed size. A replacement discards the old readout's row table and resets its mixture share. Subsequent outcomes determine how much to trust it. A multi-field candidate can win even when every one-field test fails.

[Roles](roles.h) associate a completed part $u$ with the next two bytes as one ordered outcome $c$. The observation is inserted only when both bytes have arrived. Group equal rows of $M_{uc}$ after dividing each by its greatest common divisor. The resulting classes are exact for that empirical table. A second, coarser partition tries questions on whole joint outcomes. For a candidate row and pool use the positive coordinates of their cross-multiplied difference. Split on which side of the pooled frequency each row lies, subject to support and binary squared-error reduction.

For the next-byte readout $F$, apply

$$
WF = D_r^{-1} M \big[D_c^{-1}M^\top F\big].
$$

Two sparse passes suffice. Empty classes never vote. Published roles also become inputs to new rows predicting the byte after a subsequent byte. Changed memberships receive fresh IDs. Until the next publication the model reads the previous snapshot and accumulates new observations separately.

## Learning where to predict in relative coordinates

[Relation](relation.h) learns which delay and order to use under a recurring two-byte condition. It compares raw bytes to residuals around

$$
d_1=x_{t-k},\qquad d_2=2x_{t-k}-x_{t-2k}.
$$

Fit the full distribution of $e=(x_t-d)\bmod 256$. Rotate it back by $d$ at inference. Shifting every input by $a$ shifts either $d$ by $a$ and leaves the residual unchanged. This provides an explicit way to reuse a law at new absolute values. The order, delay, conditional counts and weight are learned. The candidate operations are supplied. Linear continuation can fail, and its later forecasts compete against the rest of the model.

[Edits](edits.h) add a distinct form of reuse. Suppose a recurring anchor has period $D$ and the current offset is $k$. A past field at offset $r$ might point at this byte through a common unknown origin $h$. Instead of searching every possible origin the current example votes for

$$
h=k-x_r.
$$

Aggregate across different offsets and original values. Count whether the best prediction is the old byte at offset $k$, a common replacement, or the previous region's byte at $h+x_j$ for another earlier field $j$. Use only addresses that are already visible. An edit needs support and a margin over ordinary copying. If recently visible slots disagree with a proposed alignment, suppress the rule. The layout is learned, with a bias toward short regions and early pointers. No board dimensions, pieces, actions or image semantics occur in this code.

## Learning and acting with the same law

[Model](world.h) combines normalized byte distributions for marginal counts, local context, phrases, the context walk, exact and coarse role transitions, discovered variables and relative changes. For the observed byte update each route's share by

$$
w_i'=(1-\rho)\frac{w_iq_i(b)}{\sum_j w_jq_j(b)}+\frac{\rho}{K}.
$$

Use $\rho=1/128$, $K=8$ and restart the gate uniformly on zero total. A separate two-way update learns when the delayed residual helps. A supported edit mixes in its prediction by its empirical hit rate with two extra fallback counts. Mixtures retain one unit for every possible byte on a $2^{24}$ grid. Counts, fixed-point conversions, planning and sampling are integer operations. There is no derivative, backpropagation or external predictive model.

**Retaining a period.** A repeated byte can identify a region while also occurring in unrelated prose. Keep the original one-third frequency requirement to discover a period. For further access, index each previously learned (byte, period) with four or more stable slots. A slot needs at least eight trials and at least three quarters unchanged. Rebuild this index directly from the per-region evidence on load. Look for the actual marker one period back and apply the visible-prefix check above. Gaps at other periods no longer disqualify this candidate. Competing alignments, false matches and new observations in the same region can still change the result.

**Causal recall.** [Recall](recall.h) uses the ordered history already in the frozen key. Compare the current suffix with keys ending $d$ bytes earlier, up to length 32 within the last 256 observations. The value is the byte immediately after the key. Keep every tie at the longest positive length. The second read uses the whole recent histogram. Both use integer votes 8, 4, 2 and 1 out to distances 16, 64, 128 and 256. A flat-tie control uses one vote per matching key. All addresses and values are known before observing the answer.

For base law $p$, matched law $h$ and local law $l$, the candidate is $((64-a-b)p+ah+bl)/64$. Each coefficient belongs to $\{0,1,4,12,24,40,56,60\}$ and $a+b\leq60$. Zero weights return $p$ exactly. Otherwise reserve one mass unit per byte, apportion the remainder by cumulative integer floors and score the realized byte from those same boundaries. Skip nonzero $a$ without a match. The selector has 120 bins by match length, base confidence, agreement and plurality of matches. In each bin accumulate the integer log losses of all eligible options before any update. Require 16 examples, charge five bits for each active read and prefer the original on ties. Calibration also scores challengers when the visible forecast is protected.

**Scope of protection.** If an edit has at least eight examples and a strict majority, or the usable delayed relation has weight at least $7/8$, set $a=b=0$. This is an exact identity of all 256 probabilities between the model with and without recall at that state. A path consisting entirely of protected states has the same path mass in those two modes. The guarantee compares one fixed checkpoint. Additional learning can change $p$, the route or the future. If two candidate forecasts differ, they cannot both be preserved for one indistinguishable history. A new visible distinction can separate their uses. [Paired checks](TRAINING.md) measure what survived across checkpoints.

**Frozen swap proof.** The terminal cache key keeps the active phrase ID, the previous phrase's two currently read role IDs, the last up to 256 bytes in order and every persistent register any active rule can read. Equal keys give identical forecasts. Appending the same byte takes both phrases down the same edge and overwrites the previous phrase with the same ID. The recent bytes shift equally. Each retained register is either unchanged or receives the same update. Thus the keys remain equal. Induction preserves all continuations supported by the frozen program. Learning can change which registers are needed, so training never merges the two actual states. This sufficient key need not be minimal.

[Query](query.h) uses arbitrary-size integer path masses. Beam pruning charges the whole excluded prefix mass to uncertainty. If $R$ is retained compatible mass and $U$ bounds omitted compatible mass, the missing posterior fraction is at most $U/(R+U)$. For utilities, assign the minimum and maximum possible rewards to omitted mass to bound each option. A unique winner must clear every other bound. These are search bounds only.

For two forecast laws $p,q$, the event $S=\{b:p_b>q_b\}$ maximizes $p(S)-q(S)$ by adding every positive term and no negative one. A practical question also has to affect a decision. For a request with answer $z$ the probe computes

$$
\sum_z p(z)\max_a E[U\mid z,a]-\max_a\sum_z p(z)E[U\mid z,a].
$$

Both policies issue the same request. Only the first sees its result before acting. Compare the unrounded gain against the declared information cost. The current probe has one answer byte and one goal byte. Long action sequences and broad missing regions can exhaust the search budget.
