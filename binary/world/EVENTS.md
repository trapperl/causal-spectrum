# Learning events and forecasting farther ahead

[Commands](README.md) · [Event layer](events.h) · [Paired evaluation](evaluate_events.cpp) · [Event scoring](check_symbols.cpp) · [Action test](check_events.cpp) · [Raw results](event-scores.txt)

**The event hierarchy helped direct prediction on two new streams.** Its advantage over fixed groups was small. The older byte-by-byte rollout remained better at the most likely byte overall, especially in chess. Keeping both available gave the best average probability scores. There is still no clear gain in choosing actions.

`Stream-Hierarchy.csw` is one integer-only, gradient-free checkpoint. From the 104,624-byte [warm start](CHECKS.md), it learned from the same 1,446,517 extra bytes as [Stream-Ahead](AHEAD.md), with the same order and no resets. The extension learned 626,591, 274,962 and 127,635 completed events at its three levels. No extra training data went into the comparison. Only the external simulator uses real-valued physics.

## What changed on the two streams

The [manifest](corpus.json) pins separate project documents and simulator seeds. The first stream was 180,897 bytes with six documents, 140 pendulum starts and 14 chess games. The second was 121,096 bytes with five reports, 100 starts and ten games. Document and seed separation does not imply independent examples. Similar prose and board positions can recur. No photos or navigation recordings were supplied.

The model stays frozen. At prefix lengths 128, 145, 162 and so on, each method commits three forecasts before seeing more data. It then receives the real stream for the next prefix. Each in-range target counts once per forecast. The main table uses text bytes, the 28 sensor bytes and 68 chess state bytes, excluding framing, lengths and commands. Groups are assigned only by the evaluator. Windows overlap, so treat these as descriptive scores.

For each method the first number is percent correct on the most likely byte. The second is mean log loss in bits per target, where lower is better. A lower loss means more probability assigned to actual outcomes on a geometric average. It does not measure saved file size.

| Forecast | First accuracy | First loss | Second accuracy | Second loss |
|---|---:|---:|---:|---:|
| Repeat the last byte | 11.63% | 21.208 | 11.65% | 21.204 |
| Flat direct, no events | 26.91% | 4.802 | 28.64% | 4.793 |
| One event level | 27.52% | 4.722 | 29.29% | 4.714 |
| Fixed groups of 3, 9, 27 bytes | 27.95% | 4.723 | 29.71% | 4.717 |
| Three levels without shared views | 28.12% | 4.695 | 29.84% | 4.678 |
| **Three levels with shared views** | **28.06%** | **4.653** | **29.82%** | **4.642** |
| Greedy byte rollout | 34.32% | 6.064 | 36.40% | 5.983 |
| Flat direct plus rollout | **34.99%** | 4.592 | **37.01%** | 4.559 |
| Three levels plus rollout | 34.72% | **4.548** | 36.79% | **4.513** |

The fixed control refits its evidence using the same dictionary growth and verifies the final dictionary byte for byte. The flat and single-level comparisons remove information and also use less memory. The no-sharing comparison retains each private event row with the same weight. Sharing improved probability scores on both streams but lost 17 and 3 top guesses against private rows alone.

| Lead in bytes | First flat correct | First hierarchy correct | Second flat correct | Second hierarchy correct |
|---|---:|---:|---:|---:|
| 16 | 2,601 | 2,756 | 1,886 | 1,979 |
| 32 | 2,717 | 2,824 | 1,886 | 1,983 |
| 64 | 2,884 | 2,972 | 2,058 | 2,108 |
| All | 8,202 / 30,474 | 8,552 / 30,474 | 5,830 / 20,353 | 6,070 / 20,353 |

On the first stream the hierarchy corrected 740 flat misses and lost 390 flat hits. On the second it gained 495 and lost 255. Compared with fixed groups the net gains were only 35 and 24. Better direct forecasts alone do not establish that the boundaries are special.

I added the equal blend after seeing the first stream's gap between direct and greedy performance. The second stream checks that choice on different material. The hierarchy plus rollout got 7,487 right against 7,409 for greedy and 7,533 for flat plus rollout. On the second stream the direct hierarchy alone got 13.90% of text, 21.27% of sensors and 59.13% of chess bytes right. Greedy got 5.77%, 19.85% and 92.93%. The mix of sources matters. The chess task here is predicting serialized states. It does not test playing strength.

## Can it name a whole event?

On the first raw stream, after each actual closure the evaluator predicted the next, second and fourth strings with the checkpoint frozen. No true intermediate events were supplied inside a forecast. A hit requires the same bytes and length for the target event. For the second and fourth events this does not require the preceding predicted strings or absolute timing to be correct. These counts include framing and command bytes.

| Level | Mean span in bytes | Next targets | In vocabulary | Table exact | Assembled exact | Assembled exact outside vocabulary |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2.36 | 76,605 | 70,345 | 11,577 | 28,075 | 772 |
| 2 | 5.36 | 33,720 | 7,071 | 927 | 6,617 | 4,664 |
| 3 | 11.52 | 15,697 | 230 | 9 | 1,426 | 1,417 |

The last column is a subset of the assembled hits. A vocabulary miss can still be a string that appeared during training after the table filled. At level three the separate suffix predictor got 442 next labels right. Only eight target labels covered their entire interval, and it got none of those eight right. Counting all 442 as whole-event predictions would be misleading.

At level three assembly hit 816/15,696 second events and 192/15,694 fourth events. Repeating the prior raw string scored 168 on the fourth. The direct table scored four. The long-event vocabulary is a real bottleneck. For complete strings, the working decoder combines learned stops with the older byte chain. It does not show discovery of abstract concepts.

## Did the actions get better?

[This test](check_events.cpp) used 128 pendulum starts. After seven commands each method chose the next command from five candidates. Each choice minimized predicted absolute distance from 128 for one coordinate. The two goals were evaluated separately. This uses the full distribution, while `aimfar` targets the probability of a single byte. The method saw no real future frame. The simulator tried every possible later command sequence with common noise within a trial. The noise stream advances between trials.

| Goal | Hierarchy | Flat | Greedy | Idle | Best fixed in hindsight |
|---|---:|---:|---:|---:|---:|
| First bob vertical, 32 bytes | 31,130 | 31,130 | 31,321 | 31,314 | 31,083 |
| Second bob vertical, 64 bytes | 311,121 | 311,161 | 310,779 | 313,584 | 309,119 |

Distances are totals in quarter pixels. Divide by 640 and 3,200 respectively for the means. At the primary 64-byte goal the hierarchy changed only three of 128 choices against flat, with one win and two losses. It trailed greedy and the best fixed command. There is no convincing control advantage.

## Preservation and cost

The checkpoint grew from 59,090,469 to 93,860,812 bytes. Omitting the event extension reproduced the previous CSWORLD3 checkpoint byte for byte. The new layer does not feed the original next-byte or eight-byte predictions. New real training can still change them. The event layer has to update on every step, including hypothetical ones, so identical earlier predictions do not imply identical cost.

On a disposable continuation of 1,024 bytes, saving after 541 bytes and resuming with `v1 world` produced the same file as uninterrupted training. All six test suites passed. The event tests also passed with AddressSanitizer and UndefinedBehaviorSanitizer enabled. Older checkpoints can be read directly. When resumed, they start collecting event evidence only on the new bytes.

## How it learns

Every byte still goes through the [same model](world.h). Its [phrase dictionary](parts.h) learns counts of what follows a suffix. The [event layer](events.h) uses those counts to decide where to cut the stream. There is no label for a word, move, frame or domain in that decision.

1. Count a byte as a child at level one. At the next level a child is a completed event from the level below. A parent can close only when a child closes.
2. After at least two children, look at the successor row of the child that just ended. With at least eight observations, close when no next byte has at least half the count. With sparse evidence, close at three children. Always close at six. A strongly predictable continuation tends to stay inside the event.
3. At closure, record the span, final byte, child count, a recurring suffix within the event and the exact bytes when they fit the vocabulary. Repeat up the stack. Each level partitions the stream apart from its unfinished tail. A level-three event can span 8 to 216 bytes.

I chose the three levels, thresholds and limits. The model learns the rows, boundary locations, spellings and transitions. These are statistical boundaries. They can cross record boundaries and have no guaranteed semantic interpretation.

### Predicting the first, second and fourth events

Each level keeps two alphabets. The ending label uses an existing phrase ID up to 8,192 with suffix fallback. It can alias many events. The whole-event vocabulary holds the first 8,192 distinct byte strings at that level. It checks literal equality including length. ID zero is an escape. Two escapes never establish equality.

At each closure, update counts for the event that ended one, two and four closures ago, separately for each alphabet. Skip a pair with an unknown endpoint. A direct forecast picks the most frequent successor at that distance. Missing rows back off to the pooled mode over represented pairs at that distance. Ties favor the lower ID. At an open interval these table forecasts still refer to the last closure.

The `events` command shows `label1/2/4` for the predicted endings and `next1/2/4` for the table's whole strings in hex. `assembled1/2/4` uses a second decoder. On a copy of the live state, greedily generate bytes under the existing chain until four predicted closures. Return the first, second and fourth strings separately. At an open interval the first includes its already visible prefix. This can generate a spelling outside the table. Its predictive power comes from the older byte model. The hierarchy tells it when to stop.

### Where contextual equivalence enters

For each ending label $a$ and lead $j$ in $\{1,2,4\}$, form the sparse successor vector $C_{a,j}$. Require at least four observations for each question. Divide each vector by the greatest common divisor of its positive counts. Identical signatures across all three questions mean identical empirical normalized answers to those questions. The training checkpoint had 2,322 eligible labels and 2,319 signatures at level one, 3,154 and 3,154 at level two, and 2,475 and 2,475 at level three. Very little collapsed. This audit does not merge states or certify interchangeable downstream continuations. The old next-byte search still uses its own exact reuse key. An event-aware search would also have to preserve the stack.

The long forecasts use a softer part of [the math](../../docs/context.md). At each level, make two overlapping views of a completed event at the current prefix. One asks about span and age since closure. The other asks about the last byte and age. Age saturates at 31 and span at 64 in these keys. Each training origin contributes to both matching columns. A new origin reads normalized outcome counts from those columns. With incidence matrix $M$ between observations and views, uniformly picking a view and then one of its observations gives the shared-context walk $D_r^{-1} M D_c^{-1} M^\top$. For a new prefix use its own view memberships on the left. The implementation reads those pooled counts directly and smooths the answers. Shared evidence is a prediction heuristic, never an exact swap.

### Predicting bytes 16, 32 and 64

Save the prefix keys before any of those answers are available. At byte $t+64$ commit the actual triple $(x_{t+16},x_{t+32},x_{t+64})$ against the keys saved at $t$. A reset discards pending questions and active history. A checkpoint preserves both. Imagined bytes advance a private stack without fitting any rule.

The flat read starts from the byte frequencies, conditions on the last literal and backs off through a pair and the matched suffix within the first 32,768 phrase IDs. Detailed rows hold their latest 24 triples. Private event rows add level, suffix label and age. They smooth toward the flat law with prior weight $4+3D$ for $D$ distinct answers, also used at the detailed phrase steps. Each shared column with $n$ counts uses its private forecast as a prior of weight $32+\lfloor n/2\rfloor$. The final average gives the flat law weight four and each active view weight one. Integer cumulative rounding reserves positive support and preserves a total of $2^{24}$ units.

`far` reads the three resulting distributions directly. `aimfar` ranks supplied action strings by the probability of one requested byte at one of those distances after the action. The three estimates need not be exact marginals of the original generative chain.

`blend` also generates a 64-byte greedy path, taking the distribution just before each requested step. It averages those laws with `far` without changing either component. This costs 64 next-byte reads. For positive integer masses $a,b$ the result is either $\lfloor(a+b)/2\rfloor$ or $\lceil(a+b)/2\rceil$. It therefore retains at least half of the larger mass on each outcome. That bounds the extra log loss relative to either read by one bit per forecast. A winning byte can still change.

## Reproduce

For the original CSWORLD4 file run this recipe at commit `5025a3e4cf6dac4675faf63d50ff2b22e1fe2c69`. The [current release](TRANSFER.md) also fits predictive event roles and writes CSWORLD5.

Use a full Git checkout containing the pinned commits, Linux or WSL, GCC with C++17, Make and Python 3. The previous format can be rebuilt independently. From the project root use a fresh output directory.

~~~sh
set -eu
D="$PWD/runs/replay-events"
mkdir -p "$D/old" "$D/ahead"
git archive 9db9bb12f45b9ff7ae4c5b2f04f206a356346f1a binary/world binary/context/mass.h docs/context.md | tar -x -C "$D/old"
git archive 22e96b79de8e13bada3d2776fba47e7e3be8237f binary/world binary/context/mass.h | tar -x -C "$D/ahead"
make -C "$D/old/binary/world" OUT="$D/v1"
make -C "$D/ahead/binary/world" OUT="$D/v3"
make -C binary/world OUT="$D/bin" examples check
python3 binary/world/corpus.py "$D"
"$D/bin/experience" "$D/warm.bytes" "$D/old/docs/context.md"
"$D/bin/experience" "$D/train.bytes" "$D/train.txt" - - 960 26001
"$D/bin/experience" "$D/events.bytes" "$D/events.txt" - - 140 74021
"$D/bin/experience" "$D/blend.bytes" "$D/blend.txt" - - 100 86051
m="$D/Stream-Hierarchy.csw"
"$D/v1/world" train "$D/original.csw" "$D/warm.bytes"
"$D/v3/world" resume "$D/original.csw" "$D/Stream-Ahead.csw" "$D/train.bytes"
"$D/bin/world" resume "$D/original.csw" "$m" "$D/train.bytes"
"$D/bin/test_events" "$m" "$D/Stream-Ahead.csw"
"$D/bin/world" events "$m" -
for split in events blend
do
    "$D/bin/evaluate_events" "$m" "$D/$split.bytes" mixed --fixed "$D/original.csw" "$D/train.bytes"
done
"$D/bin/check_symbols" "$m" "$D/events.bytes"
"$D/bin/check_events" "$m" 9477301 9477302
sha256sum "$m" "$D/events.bytes" "$D/blend.bytes"
~~~

For arbitrary data use `evaluate_events MODEL INPUT raw` and `check_symbols MODEL INPUT`. Integer losses are in units of 1/65,536 bit. Mean spans and leads in the raw output use 1/65,536 byte. Checkpoints contain recoverable training sequences.
