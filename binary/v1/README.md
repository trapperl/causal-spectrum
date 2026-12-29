# World Model V1

**Work in progress.** [Design](../../desk/world-model-v1.md) · [Independent checks](../v1_audit/README.md)

## Unified online model

Use [`v1 world`](../world/README.md) to learn from a continuous stream of bytes. This is one evolving graph, one stream checkpoint and one forecast law across modalities. It can also be built on its own. [Implementation math](../world/MATH.md) · [Mixed-stream results and limits](../world/CHECKS.md)

The other commands below are earlier implementations and specialist comparisons. Their scores belong to those systems. The online model does not call them for its decisions.

## Predict and generate raw bytes

[The context model](../context/README.md) learns its hidden states by backward swaps and predicts through the shared-context operator. Use `v1 context train` to fit a byte stream or records and `v1 context next`, `generate`, `predict` or `sample` to query the saved model. This path uses the V1 checkpoint and is independent of the controllers below.

## The pendulum

A double pendulum with a motor at each joint. The model sees where two lights are, hears two microphones and chooses a pulse five times per simulated second. Nobody gives it an equation, an angle, the motor strength or an expert to copy. Development results on 128 paired new starts, 100 looks each:

| Condition | Average height, 2 is straight up | Stayed up throughout |
|---|---:|---:|
| Model | 1.97 | 127/128 |
| Motors weak | 1.88 | 117/128 |
| Motors weaken and recover, unannounced | 1.97 | 127/128 |
| Lights off for 30 looks, sound on | 1.91 | 117/128 |
| Lights off for 30 looks, sound off | 1.35 | 23/128 |
| Left and right swapped in its forecasts | −1.03 | 0/128 |
| Random pulses | −0.14 | 0/128 |
| No pulses | −0.15 | 0/128 |

These are development numbers. The arm, the goal signal and the planning settings were adjusted along the way on other starts. This is not a frozen, scored run.

## Pictures

The same checkpoint draws an animal from a name, names a photo and fills in a hidden half. It learned from 9,699 gray photos, 32 cells across, in about two seconds. Development results on 600 photos kept out of training:

| Version | Named correctly | Hidden half, average error |
|---|---:|---:|
| Model | 461/600 | 16.4% |
| Cells taken from other pictures | 348/600 | 19.2% |
| Kinds shuffled | 427/600 | 16.5% |
| One kind per name | 379/600 | 16.5% |
| Always the commonest name | 209/600 | |
| The average picture | | 19.0% |
| Mirror the visible half | | 17.4% |

Drawings are blurry but mostly recognizable as animal faces. That is a judgment by eye, not a score. With cells taken from other pictures they turn into noise. Finished halves are soft, only slightly better than mirroring, and the kinds barely help there. The number of dials and kinds was chosen after looking at these same 600 photos, so a fresh set would be needed for a final score.

Photos, drawings and the trained file stay off GitHub.

## Navigation

From two camera and sound samples and the buttons planned for the next 16 decisions, the same file forecasts whether each inner part of a first-person view will get darker, stay or get brighter. Development results on 150 starts not trained on:

| Version | Right | Squared error |
|---|---:|---:|
| Model | 90.8% | 0.129 |
| Told left and right turns the wrong way round | 85.4% | 0.215 |
| Blind, knows only the time on the route | 77.6% | 0.275 |
| Always the commonest change | 38.6% | 0.656 |

It learned from 650 starts of experiments 144 and 145. All follow nearly the same route on one map, and the starts were already scored in those experiments. So this shows a forecast on a familiar route, not navigation in new places. It forecasts coarse light only, takes no decisions yet, and does not draw the next view.

### Can photos help navigation?

[Astra's link](../../desk/transfer-v1.md) lets photos say which light patterns behave alike, while navigation says what to correct. It is built in [link.h](link.h), reversible, and saved in the checkpoint format. **It is off, because it has not earned a place.** Squared error on the tuning starts, lower is better:

| Version | Error | Against link off |
|---|---:|---:|
| Link off | 0.144047 | |
| Photos | 0.143858 | −0.13% |
| Photos, corners shuffled | 0.144040 | −0.00% |
| Photos, corners apart | 0.143863 | −0.13% |
| Navigation's own views | 0.143498 | −0.38% |
| Overlapping patterns | 0.143291 | −0.52% |
| Same pattern only | 0.141379 | −1.85% |
| No link, trained on the same extra starts | 0.128733 | −10.6% |

The photos carry a trace of real structure, since shuffling them removes the gain. But the gain misses the 0.5% bar set in advance and loses to plain practice by a wide margin. These numbers come from the starts used to choose settings. The 200 held-back starts were not opened.

## Chess

Only the rules are supplied, plus a list of things to measure on a board, such as how many rooks each side has. Nothing says what a rook is worth. The model learned from 280,000 games of its own, 120,000 of them random, in about 50 seconds. It forecasts who will go on to win, and which move will be played. It chooses by looking ahead and reading its own forecast.

**Against Stockfish 19 limited to 1320 on its own scale, its weakest rating setting,** 128 games from 64 openings with both colors, 50 ms a move for Stockfish:

| Player | Won | Drew | Lost |
|---|---:|---:|---:|
| Model, four moves ahead, about 22 ms a move | 65 | 3 | 60 |
| Model, three moves ahead, about 7 ms | 47 | 4 | 77 |
| Four ahead, judgment learned from shuffled results | 0 | 3 | 125 |

So the learned judgment does the work, not the looking ahead alone. A move here is one side's turn, and captures are followed further. Stockfish is only an opponent. None of its moves reached training. Sixteen games ran at once, which can cost Stockfish some thinking time. These are development games, not a rating.

| Other checks, 1,000 games each | Score |
|---|---:|
| One move ahead, against random play | 99.8% |
| Two moves ahead, against one | 86.1% |
| Copy taught true results against copy taught shuffled results | 88.9% |

On new games of its own, its first guess at the move played is right 27.9% of the time and one of its first three 50.2%, against 9.8% for a blind guess.

**Credit:** chess uses this engine's count rows and backoff. It does not use the shared-context operator or the exact swap rule yet, so it is not evidence for either. The board is shown from the mover's side, a symmetry that is supplied. Many quiet moves get the same forecast, and it then picks among them at random.

## Where the owner's mathematics does the work

- **Discovering what a picture is made of.** Each photo is a row of counts, so much light and so much dark in each cell. The [shared-context operator](../../docs/context.md) finds the patterns that carry over from picture to picture. The strongest 96, found approximately, become dials. A related, regularized split then sorts the photos into 192 kinds, about 64 per name.
- **The exact swap rule on dials.** Two settings of a dial are interchangeable for forecasting when every later law that can still read the dial answers all its questions the same way for both. `v1 swap` applies this test. On average the 49 settings of a dial fall into 4 groups. Comparing neighboring development photos, 47,628 of 51,156 differing settings (93.1%) are proven interchangeable. With random continuations, none of 1,086,634 later forecasts that can still read the dial changed. A deliberately broken rule is caught. Much of this is because the later laws ask few questions about earlier dials. It covers the model's own forecasts of later dials only, not light in the drawing. It now also lets reading, finishing and drawing skip work, see [Speed](#speed).

- **Discovering the hidden motor strength.** Two recordings are alike when the same situations lead to the same outcomes in both. One pass of the [shared-context operator](../../docs/context.md), with what ordinary forecasts already explain subtracted, sorts 60,000 unlabeled practice episodes into two kinds. **99.8% match the real motor setting.** On a smaller early version, repeated guess-and-refit from random starts stayed at chance, about 50%, while the operator reached 88%.
- **Evidence counts and backoff.** Every forecast is $(n+8b)/(N+8)$ down a path of learned tests.
- **The exact swap rule** is implemented and passes the independent checks. It has not been applied to the pendulum yet, so it earns no credit there.

## Speed

When no earlier dial could change a forecast, the saved row is read directly. Everything stays identical: 600 development photos read and finished, and 600 drawings, compared with the original path down to each row, cost, random number and pixel. Median milliseconds on one thread, seven alternating passes:

| Per picture | Original | Prepared | Literal | Swap rule |
|---|---:|---:|---:|---:|
| Read | 0.970 | 0.425 | 0.093 | 0.092 |
| Finish a half | 6.084 | 3.382 | 1.573 | 1.555 |
| Draw | 0.013 | 0.014 | 0.013 | 0.013 |

Prepared saves known costs in advance. Literal also skips a lookup when nothing the law reads has moved. A cold run over all 600 photos fell from about 283 to 120 ms.

**Most of the gain is not the swap rule's.** 92.7% of forecasts come from laws that never look back at an earlier dial. Another 1.0% look back and find nothing moved. The swap rule adds 0.5%, and 5.8% are still looked up. Its time is within a few percent of Literal. It is on by default because it is exact and no slower. It costs 1 ms to set up, 186 KB of tables and 113 KB of saved costs.

## Parts from bytes (A43, first version)

[parts.h](parts.h) finds parts from the original bytes, with no idea of edges, faces or words. Pictures: each light byte gets one of 16 kinds. Each 2 x 2 block of kinds then gets one of 16 kinds, through four levels, and the top level is conditioned on the name. Kinds are exact row classes merged by least loss, decided from what the parent above sees (the outside question). Detail indices keep every original byte, so a picture comes back exactly. Text: the byte history goes up to six bytes back, with an optional history of byte kinds. Development numbers, from `v1 parts`, not a scored run:

| Pictures, 600 new photos | bits per byte | named | left half shown, name guessed |
|---|---|---|---|
| raw bytes, causal law | **6.02** | | |
| parts found from bytes | 6.63 | 267 | 63 of 150 |
| random parts, same shape | 7.83 | 209 | 54 of 150 |
| one level of parts only | 6.81 | 209 | |

| Text, 89 new documents | bits per byte | next byte right |
|---|---|---|
| bytes only | **1.715** | 65.5% |
| with byte groups found | 1.721 | 65.5% |
| with random byte groups | 1.719 | 65.5% |

- **Raw bytes win on both.** The learned parts beat random parts and one level of parts, so the grouping is real, but it does not pay for itself yet. Following A43, this route is not used by `train`.
- With 20,000 to 2,000,000 training bytes of text, byte groups still lost at every size, by 0.29 to 0.02 bits per byte. A second history layout lost by more.
- Byte groups found in text include digits, capitals, closing punctuation `%,.;?` and vowel pairs such as `ao` and `iu`. Picture byte groups are bands of brightness.
- Drawings from the name alone are noise. A completed right half keeps the left half exactly but is noisy. The dials remain far better for drawing (461 of 600 named).
- Tests ([test_parts.cpp](test_parts.cpp), 20 checks): Astra's 00/01 example and a forced split, the four-way fixture where pieces matter only together, exact round trip, hidden bytes having no influence before they are revealed, inside sums equal to full enumeration, and save/load.
- **Not done yet:** no layout search (2 x 2 blocks only, no lagged or displaced origins), no range-coded size (bits are ideal code lengths), no removed-parent refit, no comparison with the shared-context proposal, block kinds not used inside the text stream, no withheld-placement reuse test, and no occurrence trace beyond counts per level.

Text: this repository's own markdown files of at least 200 bytes, split by file into 729 to learn from and 89 new (a file is new when the SHA-256 of its path, read as a number, divides by 8), joined with zero bytes.

## Departures and overlap with known methods

- Keeping the strongest patterns of this operator on light and dark counts is closely related to correspondence analysis and principal components. The use inside this engine is ours. The step itself is not new.
- Dials are sliding amounts, not exact swap classes. The exact rule is measured on them but does not change what is drawn or named.
- No learned link is active between the parts yet. They share the engine and the file, not evidence.
- Drawings for the page stay a quarter closer to their kind than a true sample.

## What is supplied

For pictures: the three names, the cell grid, mirrored copies of each photo, and the number of dials and kinds. For the pendulum:


The simulated arm, camera and microphones. Four position measurements, the center of the light in each of two color planes. Loudness and pitch per ear. The goal signal, how far the lights are from standing straight up. Two hidden kinds are assumed. The planner looks six pulses ahead with 32 sampled futures and 256 candidate histories, more than the 32 histories in the design. Physics uses ordinary decimals. Learning, forecasting and choosing use integers only.

The arm moves in light gravity and was slowed until the camera could resolve a pulse. A heavier, faster arm fell much more often.

## Run it

~~~sh
mkdir -p runs/v1
g++ -std=c++17 -O3 -march=native binary/v1/v1.cpp -o runs/v1/v1 -pthread
runs/v1/v1 train runs/v1/model.v1          # about 40 seconds on 32 threads
runs/v1/v1 check runs/v1/model.v1 128
# with pictures: one byte of name, then 32 x 32 bytes of light, repeated
runs/v1/v1 train runs/v1/model.v1 60000 PHOTOS
runs/v1/v1 name runs/v1/model.v1 NEW-PHOTOS
runs/v1/v1 swap runs/v1/model.v1 NEW-PHOTOS
runs/v1/v1 speed runs/v1/model.v1 NEW-PHOTOS
# with chess, 40,000 games a round, after the navigation file
runs/v1/v1 train runs/v1/model.v1 60000 PHOTOS NAVIGATION 40000
runs/v1/v1 chess runs/v1/model.v1 1000
runs/v1/v1 look runs/v1/model.v1 4 e2e4 e7e5 g1f3
runs/v1/v1 scramble runs/v1/model.v1 runs/v1/scrambled.v1
node binary/chess_stockfish.js runs/v1/v1 runs/v1/model.v1 4 STOCKFISH elo:1320 0 64
g++ -std=c++17 -O2 -fsanitize=address,undefined binary/v1/test_chess.cpp -o runs/v1/test_chess -pthread && runs/v1/test_chess
# with navigation: pack the private 144 and 145 trials first
python3 binary/v1/nav_export.py NAVIGATION 144-FOLDER 145-FOLDER
runs/v1/v1 train runs/v1/model.v1 60000 PHOTOS NAVIGATION
runs/v1/v1 ahead runs/v1/model.v1 NAVIGATION
runs/v1/v1 transfer PHOTOS NAVIGATION
g++ -std=c++17 -O1 -fsanitize=address,undefined binary/v1/test_link.cpp -o runs/v1/test_link -pthread && runs/v1/test_link
runs/v1/v1 broken PHOTOS NEW-PHOTOS
# parts from bytes: text is documents separated by zero bytes
runs/v1/v1 parts PHOTOS NEW-PHOTOS TEXT NEW-TEXT runs/v1/parts.v1
g++ -std=c++17 -O1 -fsanitize=address,undefined binary/v1/test_parts.cpp -o runs/v1/test_parts -pthread && runs/v1/test_parts
runs/v1/v1 draw runs/v1/model.v1 NEW-PHOTOS > runs/v1/art.json
python3 binary/v1/pictures.py runs/v1/art.json runs/v1/pictures.html
runs/v1/v1 watch runs/v1/model.v1 1 > runs/v1/trace.json
python3 binary/v1/viewer.py runs/v1/trace.json runs/v1/watch.html
g++ -std=c++17 -O1 -fsanitize=address,undefined binary/v1/test_pict.cpp -o runs/v1/test_pict -pthread
runs/v1/test_pict                          # small picture checks on invented data
g++ -std=c++17 -O2 binary/v1/bridge.cpp -o runs/v1/bridge
python3 -B binary/v1_audit/check.py --adapter runs/v1/bridge
~~~

All 63 of Astra's public checks pass through [the bridge](bridge.cpp), which calls the same memory, loans, evidence sharing and swap rule.
