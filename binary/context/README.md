# A byte model from contextual equivalence

[The swap criterion](../../docs/context.md) defines the hidden states. [Backward closure](../../docs/quantum.md#r136) decides which distinctions have to survive. The shared-context operator defines the transition law between them. Both generation and filling holes read that law.

There are no fitted feature extractors, task labels, neural weights or gradients in this path. The inputs are ordered bytes. The learned parameters are a graph and integer counts. The graph lives in V1's existing checkpoint under `context byte model 1`. The command runs independently of the specialized teachers. Supplying a base checkpoint preserves its other tables. They do not yet use the learned states for control or drawing.

## Use it

Run from the repository root with a C++17 compiler. Choose a fresh output path. This example fits a small development model on the author's math note, then reloads it. No external data or packages are needed.

~~~sh
mkdir -p runs/v1
g++ -std=c++17 -O2 -pthread binary/v1/v1.cpp -o runs/v1/v1
runs/v1/v1 context train runs/v1/bytes.v1 docs/context.md 6 1 64 1
runs/v1/v1 context info runs/v1/bytes.v1
runs/v1/v1 context next runs/v1/bytes.v1 636f6e74657874
runs/v1/v1 context generate runs/v1/bytes.v1 636f6e7465 55 7
runs/v1/v1 context predict runs/v1/bytes.v1 '636f??746578' 2
runs/v1/v1 context sample runs/v1/bytes.v1 '636f??746578' 7
~~~

The prefix `636f6e7465` spells “conte”. All inputs and generated outputs are hexadecimal so that zero and 255 work too. Each `??` hides one byte. The sample above filled “co?tex” as “contex” on the development checkpoint. A prefix may be empty. The probability of each byte is its displayed integer divided by the displayed total. A missing row in the output has zero probability.

| After `v1 context` | Operation |
|---|---|
| `train OUT DATA WIDTH STRIDE [WALK [NOISE [BASE]]]` | Fit all complete windows, optionally starting with an existing V1 file and replacing its context table. OUT is a new checkpoint. |
| `info FILE` | Count original prefixes, learned states and layers that needed probability rounding. |
| `next FILE HEX` | Forecast one byte given the last WIDTH minus one bytes or the entire shorter prefix. |
| `generate FILE HEX COUNT SEED` | Sample COUNT bytes, sliding the window one byte at a time. Output includes the prefix. |
| `predict FILE MASK INDEX` | Condition on every visible byte in one WIDTH-byte record. Query a hidden zero-based index. |
| `sample FILE MASK SEED` | Draw one joint completion that preserves every given byte. |

Choose stride 1 for one continuous stream. Choose stride equal to width for separate fixed-length records, for example observation, command, outcome. A partial record is rejected in that mode. Do not concatenate unrelated episodes with stride 1. For action questions reveal the observation and command, hide the outcome, then condition. A forecast learned from recorded choices is observational. It does not establish the effect of an untried intervention.

## What the model learns

Take the final state to be one shared end. Work backward. At each depth count how often prefix $i$ led to column $c=(b,s')$, the next byte and the successor state. Divide the counts in each row by their greatest common divisor. Give identical rows one state ID and add their original counts. Repeat one level earlier. Two prefixes predicting the same next byte can still get different states when later continuations differ.

Inductively, the successor state identifies the entire empirical distribution over remaining bytes. Equal normalized rows therefore give the same empirical continuation law. Conversely identical continuation laws imply the same byte marginals and the same conditional suffix law after each supported byte, hence equal rows. This is the coarsest such partition of the observed prefixes at that depth. It is an exact statement about the fitted finite table. New data can split any of its states.

For the pooled matrix $M$ at a depth, form the row and reverse normalizations

$$
P=D_r^{-1}M,\qquad B=D_c^{-1}M^\top,\qquad W=PB.
$$

A state predicts through

$$
T=(1-\lambda)P+\lambda WP .
$$

The shared branch chooses a context, a state sharing it, then that state's next event. The direct branch preserves distinctions that averaging can weaken. Walk strength $\lambda$ defaults to 64/256 and can be set from 0 to 256 units. A second setting, NOISE, defaults to 1/256. With that probability the emitted byte is uniform while the hidden state still advances. This engineering choice supplies support to unseen inputs. Set it to zero for strict support. Neither setting defines the swaps.

For records `Ax Ay By Bz`, the shared `y` lets the walk from A reach B with probability 1/4. With full sharing and zero noise the chance of `z` after A becomes 1/8. With sharing off it is zero. This is the explicit mechanism for producing a new combination. It can also be wrong. No improvement on natural data is assumed.

A visible byte multiplies each event by its observation likelihood. A hidden byte sums over all emissions. Pass these weights forward from the start and backward from the end, then multiply the two messages at the queried position. To complete a record, sample successive events with weights proportional to the transition, current observation and backward message. This uses all the evidence without feeding any hidden byte to the model. The rolling stream uses the same finite-window law repeatedly. It has no persistent state beyond its window.

## Precision and limits

[model.h](model.h) uses sparse passes over the graph, with no dense state-by-state matrix. It uses a common exact denominator when it fits in $2^{30}$ and otherwise normalizes to that scale by largest remainder, breaking ties by stored arc order. At most $2^{30}$ windows are accepted. All observed arcs stay positive. [mass.h](mass.h) accumulates arbitrary-length nonnegative integer path weights. Conditioning and sampling are exact for the compiled probabilities. Unsupported evidence with zero noise raises an error. The integer state partition is made before any rounding.

This is a CPU implementation for bounded records. Its worst-case trie space grows with windows times width. One masked query scans the graph with growing integer precision. Generation recomputes a window each step. State count reduction is not a file compression ratio. There is no claim of competitive long-context performance, visual quality or reuse across domains. The current hierarchy is over prefixes, with no assumption about objects or spatial layout.

## Check it

~~~sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror binary/context/test.cpp -o runs/v1/test_context
runs/v1/test_context
~~~

The checks include delayed distinctions, proportional counts, a four-way dependency invisible to every proper subset, forward and reverse conditionals, byte 0 and 255, and replay. The parity fixture supplies every input combination. It checks representation and inference, not extrapolation from missing examples.
