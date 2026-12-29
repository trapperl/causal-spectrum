# Eight-byte prediction in the continuous world model

[Usage](README.md) · [Learned forecasts](ahead.h) · [Block selection](query.h) · [Frozen scores](ahead-scores.txt) · [Action test](check_ahead.cpp)

The model estimates each of the next eight bytes from one visible history. It also offers a separate decoder for a whole eight-byte string. The first calculation helped with individual predictions and one control goal. Whole strings benefited from checking the proposals against the existing joint law.

## What the model learned

The [previous checkpoint](TRAINING.md) already learned the first byte. This build fits seven more readouts in the same pass through the same 1,446,517 added bytes, starting from the same 104,624-byte warm start. It published 1,446,510 complete overlapping windows. No extra observations, domain switches, gradients or real-valued model operations were introduced.

At a prefix ending in $x_t$, save the actual phrase ID. Only after observing $x_{t+8}$ can that origin contribute a complete continuation $B_t=(x_{t+1},\ldots,x_{t+8})$. Save the seven outstanding origins across checkpoints. A manual reset clears them. New phrases cannot retroactively claim observations made before their discovery.

- **Phrases.** Use the existing factor-closed phrase dictionary. For a matched phrase and a sequence of shorter suffixes, retain the latest 32 whole continuations per nonliteral phrase. A read projects each block onto its requested coordinate. From short to long suffixes, update a distribution by $(n_b+k p_b)/(N+k)$ using $k=2+2D$ for $D$ distinct observed answers. The one-byte suffix has its own counts over the stream. A supported literal pair can also have a longer-running raw count row.
- **Motion and repetition.** For each frequent pair of prefix bytes and each horizon $h=2,\ldots,8$, compare a raw outcome row with predicting a residual relative to $x_{t+h-d}$ or $2x_{t+h-d}-x_{t+h-2d}$. Require $d\geq h$ and all operands inside the original 128-byte prefix. The first 64-example selection batch ends at eligible example 128 and selection repeats every 2,048 examples. Minimize empirical code length plus two bits per distinct residual and ten bits for a nonzero delay. New coordinates start fresh counts from the selection batch. An unchanged coordinate keeps accumulating. Rotate residuals modulo 256 and smooth with the phrase forecast.
- **Indexed edits.** Move the target offset forward by $h-1$ inside the existing learned period. Read pointers and check alignment using only the original visible slots. Stop at the boundary of the region. A majority rule can copy or replace the future slot without supplying the intervening bytes.

All distributions use integer cumulative rounding with a final positive floor and sum to $2^{24}$. The original frozen equivalence key already retains the phrase and the ordered 256-byte ring. Those suffice for all extra reads, and the shared first forecast is unchanged.

## Three different requests

`ahead` reports the eight marginal modes and their masses. A direct estimate for byte eight does not use the answers for bytes one through seven. These learned distributions need not be the exact marginals of the older chain.

`aim` ranks candidate action strings by their forecast probability of a requested byte at a given horizon. It returns a model estimate. The original `plan` remains available for search with explicit truncation bounds.

`block` is for a coherent continuation. Compare the greedy path, the eight separate modes and the most frequent whole continuation in the longest available phrase window. The last proposal is absent without a matching window. Score each candidate $b$ by

$$
\prod_{i=1}^8 Q(b_i\mid x_{\leq t},b_{<i}).
$$

The common denominator is $2^{192}$. Compare integer numerators exactly and keep greedy on ties. This guarantees at least the greedy path's model probability. It cannot guarantee correctness or global optimality. This extra search costs more forecasts. Ordinary sampling is unchanged.

## Fresh, frozen comparison

We used the previous development stream to inspect the direct forecasts. They hit 2,418 complete blocks versus 2,445 for greedy, motivating the joint check. The following evaluation uses [seven separate project documents](corpus.json), 160 simulated pendulum starts and 16 chess sequences, with a new seed. Topics and openings can overlap training. The simulator uses floating-point physics. Reporting below rounds integer measurements to decimals.

The [evaluator](evaluate_ahead.cpp) issued all predictions before consuming any of the eight answers. It then advanced on all eight true bytes. Each chunk sits entirely in text, the first 24 of 28 sensor bytes, or the 64 board squares. Framing, commands, trailing bytes and board metadata still entered the history. We scored 161,704 of 183,862 stream bytes in 20,213 nonoverlapping chunks. No model state was reset at a modality change.

| Positions 2–8 | Greedy accuracy | Direct accuracy | Greedy bits per byte | Direct bits per byte |
|---|---:|---:|---:|---:|
| Text | 18.43% | 21.78% | 6.562 | 4.590 |
| Sensors | 31.68% | 31.46% | 5.662 | 5.144 |
| Chess squares | 98.76% | 98.67% | 0.160 | 0.121 |
| **Combined** | **48.14%** | **49.07%** | **4.254** | **3.428** |

Greedy uses its own most probable intervening bytes. These scores compare forecasts at each position against truth. They do not measure joint compression or exact marginalization of the old model. Direct prediction gained 6,560 individual hits and lost 5,232. Accuracy fell at position two and rose at positions three through eight. At eight it reached 44.63% versus 43.21%. Last-byte conditional counts fitted to the complete training stream scored 29.11% over positions two through eight. Repeating the latest byte scored 16.35%.

| All eight bytes correct | Greedy | Separate modes | Joint check |
|---|---:|---:|---:|
| Text, 6,325 chunks | 145 | 136 | 201 |
| Sensors, 7,680 chunks | 150 | 151 | 216 |
| Chess, 6,208 chunks | 6,100 | 6,066 | 6,134 |
| **Total** | **6,395** | **6,353** | **6,551** |

The joint check replaced 1,253 greedy proposals. Of the 161 additional correct chunks, 114 came from observed continuations and 47 from direct modes. It lost five earlier successes, all in text. Most correct blocks are near-static chess squares. Text exactness remains low at 201/6,325.

## Did it improve a decision?

On 256 other simulated starts each method chose one of five commands before observing any outcome. The preselected goal was to minimize expected distance of the second bob's horizontal camera coordinate from 128. This is byte three after the action, within one frame. The test uses the full distribution for expected distance, whereas the `aim` CLI scores an exact byte. Each method saw the same seven warm-up commands and observations. The simulator then evaluated all five branches with matched noise.

| Goal | Direct distance | Greedy distance | Idle | Best in hindsight |
|---|---:|---:|---:|---:|
| First horizontal | 4,695 | 4,695 | 5,142 | 4,661 |
| First vertical | 12,832 | 12,794 | 12,836 | 12,641 |
| **Second horizontal** | **3,132** | **3,354** | **3,361** | **3,075** |
| Second vertical | 25,893 | 25,883 | 25,928 | 25,567 |

Distances are sums in quarter pixels. On the primary goal, direct won 150 starts, lost nine and tied on 97. This is 6.62% less total distance than greedy, about 0.22 pixel per start. The old eight-path beam had overlapping bounds on every start. Picking the highest displayed lower bound in those cases scored 3,402. All methods remain available. The vertical goals regressed slightly, and this test says nothing about eight successive moves or balancing the pendulum.

## Preservation and cost

`Stream-Ahead.csw` has 59,090,469 bytes, up from 35,106,799. The original checkpoint is recovered byte for byte by omitting the added evidence and writing the previous format. On the earlier 135,980-byte test the old and new next-byte results agreed, with 79,048 correct and no top-choice gains or losses. Position one also passed full 256-entry equality checks against the ordinary forecast in every new chunk.

Across a 1,024-byte continuation on a disposable copy, stopping after 541 bytes and resuming with `v1 world` produced the same checkpoint as uninterrupted training. The direct block predictor and whole-path selector are optional reads. Continuing training on new data can still change the underlying model. Checkpoints contain recoverable training sequences.

## Reproduce

For the original CSWORLD3 file, run this recipe at commit `22e96b79de8e13bada3d2776fba47e7e3be8237f`. The [current build](EVENTS.md) also trains event forecasts and writes CSWORLD4.

Use Linux or WSL with GCC, Make, Python 3 and a Git checkout containing the pinned commits. From the project root use a fresh working directory for the outputs. This also compiles the previous release independently to verify the new learner's original state.

~~~sh
set -eu
D="$PWD/runs/replay-ahead"
mkdir -p "$D/old" "$D/retained"
git archive 9db9bb12f45b9ff7ae4c5b2f04f206a356346f1a binary/world binary/context/mass.h docs/context.md | tar -x -C "$D/old"
git archive 832bb81fb9df4fdf7e06b927752b9ddee6397456 binary/world binary/context/mass.h | tar -x -C "$D/retained"
make -C "$D/old/binary/world" OUT="$D/v1"
make -C "$D/retained/binary/world" OUT="$D/v2"
make -C binary/world OUT="$D/bin" examples check
python3 binary/world/corpus.py "$D"
"$D/bin/experience" "$D/warm.bytes" "$D/old/docs/context.md"
"$D/bin/experience" "$D/train.bytes" "$D/train.txt" - - 960 26001
"$D/bin/experience" "$D/ahead.bytes" "$D/ahead.txt" - - 160 62081
cat "$D/warm.bytes" "$D/train.bytes" > "$D/full.bytes"
m="$D/Stream-Ahead.csw"
"$D/v1/world" train "$D/original.csw" "$D/warm.bytes"
"$D/v2/world" resume "$D/original.csw" "$D/retained.csw" "$D/train.bytes"
"$D/bin/world" resume "$D/original.csw" "$m" "$D/train.bytes"
"$D/bin/test_ahead" "$m" "$D/retained.csw"
"$D/bin/evaluate_ahead" "$m" "$D/ahead.bytes" mixed --train "$D/full.bytes"
"$D/bin/check_ahead" "$m" 9476301 9476302
sha256sum "$m" "$D/ahead.bytes"
~~~

The [score record](ahead-scores.txt) includes hashes, per-horizon counts and integer losses in units of 1/65,536 bit. With an arbitrary binary stream use `evaluate_ahead MODEL INPUT raw`. The last partial chunk is consumed and excluded from scoring.
