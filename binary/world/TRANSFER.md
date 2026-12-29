# Do different event spellings predict the same future?

[Usage](README.md) · [Tree](role_tree.h) · [Estimation and comparison](transfer.h) · [Scorer](evaluate_transfer.cpp) · [Development scores](transfer-scores.txt) · [Second stream](transfer-confirm.txt)

**A small gain survived, with a much simpler explanation for most of the improvement.** On the second stream, blending the original predictor with a short literal suffix predictor gained 384 correct bytes. Using learned event roles in that blend gained another 13. The role contribution was easier to see in probability scores on unfamiliar events. This does not demonstrate semantic understanding.

## Real examples

On the trained file, `question` and `position` both land in role 58 at level three. Their actual observed future pairs differ. A space followed by 8 (hex `2038`) appeared once in 32 estimation examples after the former and zero times in 19 after the latter. A shared role is useful as a candidate, but it is insufficient evidence for an exact swap. For `question` the learned mixture actually uses zero quarters of extra role evidence on the first byte because the literal suffix has enough history.

Two different sensor-like byte strings have the same empirical distribution after 20 and seven observations. These observations cannot establish population equality. A third comparison has no evidence for one spelling, so the model abstains.

~~~sh
W=runs/world/world
M=Stream-Roles.csw
$W roles "$M"
$W role "$M" 3 7175657374696f6e
$W swap "$M" 3 7175657374696f6e 706f736974696f6e
$W swap "$M" 3 84b881f000e8fffe38ff 81f000e8fffe38ff
$W swap "$M" 3 7175657374696f6e f1e2d3c4a5968778
$W predict "$M" -
$W sample "$M" 54686520 32 7
~~~

`role` and `swap` take proposed whole event spellings in hex. Length is checked, but the query alone cannot establish whether the supplied spelling would close in a given stream. `predict` and `sample` use the model's actual stream boundaries.

| Level | Completed examples | Learned leaves | Spellings with at least 4 measured pairs | Distinct exact pair laws |
|---|---:|---:|---:|---:|
| 1 | 626,590 | 137 | 5,683 | 5,565 |
| 2 | 274,961 | 133 | 2,084 | 1,990 |
| 3 | 127,634 | 121 | 119 | 117 |

## Tests on new data

The integer learner started at the same 104,624-byte warm start as [V4](EVENTS.md) and learned from the same 1,446,517 additional bytes. Two new streams interleaved seven project reports each with 100 and 110 simulated pendulum starts and ten and eleven chess games. The [manifest](corpus.json) fixes the documents, byte order and seeds. No photos or navigation records were included. The simulator uses floating-point physics. The model uses integer arithmetic without gradients.

### Transfer from an unfamiliar event

A source counts as novel only when its complete byte string occurs **nowhere** in the entire training stream. The scorer tests literal substring membership across boundaries, including the warm start. It never filters examples by the future. At each eligible closure predict the next byte, then predict the following byte given the true first byte. A complete pair contributes two scored predictions. The model stays frozen. These are overlapping measurements at three levels. The same physical byte can contribute at multiple levels.

| On novel sources | First correct / 37,874 | Bits per byte | Second correct / 40,528 | Bits per byte |
|---|---:|---:|---:|---:|
| Last two bytes with backoff | 10,509 | 4.3534 | 11,354 | 4.2817 |
| Add span and last byte | 10,501 | 4.3519 | 11,344 | 4.2800 |
| Add scrambled spelling groups | 10,509 | 4.3534 | 11,354 | 4.2817 |
| Add learned roles | 10,623 | 4.2968 | 11,484 | 4.2358 |
| Original full predictor | 14,998 | 3.5599 | 16,413 | 3.4824 |
| Original with protected suffix blend | 14,949 | 3.5452 | 16,586 | 3.4518 |
| Original with protected role blend | 14,964 | 3.5320 | 16,587 | 3.4401 |

The learned grouping gained 114 and 130 top choices against the short suffix alone. Counting only the first appearance per novel spelling per level, the gains were 87 and 103. On top of the protected suffix blend, the gains shrank to 15 and one. Against the unmodified full predictor the protected role blend lost 34 on the first set of novel cases and gained 174 on the second. Mean log loss improved on both. Lower loss means greater geometric mean probability assigned to the actual answers.

### Full stream, each byte once

I chose the protected equal mixture after the first stream, before reviewing scores for the second. This table includes every byte, including metadata and the final partial event. This is a descriptive comparison on two related streams. There is no independent-trials claim.

| Method | First correct / 134,975 | Bits per byte | Second correct / 156,117 | Bits per byte |
|---|---:|---:|---:|---:|
| Original V4 | 77,291 | 2.4752 | 91,734 | 2.3723 |
| Protected suffix blend | 77,358 | 2.4431 | 92,118 | 2.3375 |
| Protected role blend, `predict` | 77,396 | 2.4400 | 92,131 | 2.3352 |
| Clipped ratio correction | 77,233 | 2.4778 | 91,600 | 2.3759 |

On the second stream the shipped blend gained 3,137 and lost 2,740 choices against the original. It protects majority forecasts, with no guarantee for uncertain ones. The original `next` and `generate` commands are unchanged. Removing the new section recovered the earlier checkpoint byte for byte. The file grew by 11,446,796 bytes to 105,307,608 bytes. A 1,024-byte continuation split at 541 bytes and resumed with `v1 world` matched uninterrupted training exactly.

### Joint-only check

In the [controlled test](test_transfer.cpp) four source spellings end with the same two bytes. They all have the same first- and second-byte marginals. In one class the second outcome copies the first and in the other it flips it. The learner selected a joint question. For two new spellings and both possible first bytes the learned role gave the correct second byte more than half the mass. The suffix read was identical across the two classes. This tests the mechanism in isolation.

## What counts as the same role?

At one level of the [event hierarchy](EVENTS.md), let $x$ be a **complete** interval of bytes ending at position $t$. Its measured context here is the ordered pair $Y=(b,c)=(x_{t+1},x_{t+2})$ at that boundary. Even the smallest next event contains two bytes. Use a separate table per level. The input does not tell the model whether $x$ contains prose, a chess move, sensor values or a mixture.

There are two ways to compare spellings.

- **Exact empirical comparison.** On tracked spellings with at least four estimation examples each, `swap` compares the entire pair distributions by integer cross-products. If $C_x(y)n_z\ne C_z(y)n_x$ for any outcome $y$, it returns one such witness, the two counts and totals. If all agree it returns `equal`. With insufficient evidence it returns `unknown`. The summary counts distinct exact signatures by dividing by the GCD. Only the first 8,192 whole spellings at each level have stable vocabulary IDs. No two unknown IDs are declared equal.
- **Predictive role.** A learned sequence of binary questions routes a spelling to a leaf, even on its first appearance. All spellings in a leaf contribute to one distribution. The model keeps their literal evidence too. Two spellings can share a leaf and have a separating witness. Exact equality for this pair question does not imply equal responses to other actions or longer continuations.

This implements the finite weighted test in [the context note](../../docs/context.md) and uses the [joint-information example](../../docs/quantum.md) to motivate looking at pairs. There is no assertion of dynamical closure. A predictive role never licenses replacing a history in the exact planning search.

### Choosing the questions

At each level the first 16,384 completed examples choose the tree. Its questions then freeze. **Only later examples** estimate the laws and calibrate sharing. Saving early preserves the incomplete discovery sample. Saving later preserves the tree, calibrated rows and scores. A reset clears pending observations via the original event stack. Ending the input between the two outcome bytes and resuming preserves the pair.

The supplied search space is 28 families of byte measurements, including positions, span, byte differences, equality, changes and joint high bits. The algorithm learns which measurements to use, which **sets** of values to group, and which future questions justify the groups. It considers every sufficiently frequent question about either next byte or their joint value in a node. This avoids enumerating all subsets of spellings.

For one question, let $H$ of $N$ examples answer yes. For a source measurement value $v$, let $h_v$ of $n_v$ answer yes. Select values satisfying

$$
n_v\ge4 \quad\text{and}\quad N h_v > H n_v.
$$

This is the positive discrepancy side of the normalized context comparison. For the selected child with $h$ hits in $s$ examples, the total drop in binary squared error is

$$
\Delta=\frac{(Nh-Hs)^2}{Ns(N-s)}.
$$

Compute it in units of $2^{-24}$ with a 128-bit intermediate. Take the largest score above one total unit. Require at least eight hits and eight misses in the parent and at least 32 examples per child. Stop at depth eight. The [tree builder](role_tree.h) inverts outcome lists and visits their occupied values. This is a restricted greedy search with manually chosen limits. It need not find the best partition.

### How a role changes a forecast

The [transfer layer](transfer.h) factors the joint law into $P(b\mid x)P(c\mid x,b)$. For the second step every method receives the actual first byte when scoring, or its own generated byte when sampling. It never receives $c$ before it predicts $c$.

The suffix baseline backs off from the last two bytes to the last byte, then the level-wide row and uniform. Each count row smooths toward its prior with weight $4+2D$ for $D$ distinct outcomes. Three additional reads smooth a group row toward that baseline. They use length with last byte, a deterministic scrambled spelling with the same number of buckets as learned leaves, or the learned leaf. The scrambled groups can have different sizes and do not preserve leaf frequencies.

For each read choose a mixture of that row and the baseline in quarter steps from zero to one. Keep cumulative integer log loss **before** inserting each training example. Separate the two steps and the literal-pair support bands 0, 1–7, 8–63 and 64 or more. Ties favor less sharing. Calibration uses the observed byte's scalar probability rounded down with a one-unit floor. Inference normalizes all 256 entries with cumulative rounding. The controls and their scores occupy space in this development checkpoint.

`predict` and `sample` use the highest available level at a closure or one byte later. Write $p$ for the original model, $q$ for the suffix read and $r$ for the read with learned roles. The shipped policy averages $p$ and $r$ equally with cumulative rounding. The same protection rule applies to this mixture and to a competing ratio correction. The ratio comparison uses

$$
p'(y)\ \propto\ p(y)\,\mathrm{clip}\!\left(\frac{r(y)}{q(y)},\frac12,2\right).
$$

Ratios use 16 fractional bits. For that correction the normalized result reserves at least one unit for every byte and sums to $2^{24}$. Both policies keep the original when no trained level is active or the original top probability reaches one half. The ratio method also keeps it when the two auxiliary reads agree. The ratio transfers the relative change from the role read. It is a heuristic because the two sources of evidence can overlap. This is why the evaluator checks the resulting full model separately.

## Reproduce

From a full Git checkout with the commits below, use Linux or WSL, GCC with 128-bit integers, Make and Python 3. Use fresh output paths. Training the previous checkpoint independently is optional for the byte-equality check.

~~~sh
set -eu
D="$PWD/runs/replay-roles"
mkdir -p "$D/old" "$D/hierarchy"
git archive 9db9bb12f45b9ff7ae4c5b2f04f206a356346f1a binary/world binary/context/mass.h docs/context.md | tar -x -C "$D/old"
git archive 5025a3e4cf6dac4675faf63d50ff2b22e1fe2c69 binary/world binary/context/mass.h | tar -x -C "$D/hierarchy"
make -C "$D/old/binary/world" OUT="$D/v1"
make -C "$D/hierarchy/binary/world" OUT="$D/v4"
make -C binary/world OUT="$D/bin" examples check
python3 binary/world/corpus.py "$D"
"$D/bin/experience" "$D/warm.bytes" "$D/old/docs/context.md"
"$D/bin/experience" "$D/train.bytes" "$D/train.txt" - - 960 26001
"$D/bin/experience" "$D/transfer.bytes" "$D/transfer.txt" - - 100 92141
"$D/bin/experience" "$D/confirm.bytes" "$D/confirm.txt" - - 110 94261
cat "$D/warm.bytes" "$D/train.bytes" > "$D/full.bytes"
m="$D/Stream-Roles.csw"
"$D/v1/world" train "$D/original.csw" "$D/warm.bytes"
"$D/v4/world" resume "$D/original.csw" "$D/Stream-Hierarchy.csw" "$D/train.bytes"
"$D/bin/world" resume "$D/original.csw" "$m" "$D/train.bytes"
"$D/bin/test_transfer" "$m" "$D/Stream-Hierarchy.csw"
"$D/bin/world" roles "$m"
for split in transfer confirm
do
    "$D/bin/evaluate_transfer" "$m" "$D/$split.bytes" "$D/full.bytes" mixed
done
sha256sum "$m" "$D/full.bytes" "$D/transfer.bytes" "$D/confirm.bytes"
~~~

The score files use bits in units of 1/65,536. For arbitrary streams omit `mixed`. Only the evaluator reads the supplied training bytes to classify novelty. It checks length and tail. Verify the hashes before using the result. `novel_first` counts each spelling once per level per evaluation stream. Domain labels describe the last byte of the source. The stream has no resets. The two direct mixtures without majority protection are reported as `role_mix` and `suffix_mix`. The `adjust` rows are the ratio tests. `gates` in the checkpoint summary lists the role row weight in quarters, by increasing support for the first step, then for the second.
