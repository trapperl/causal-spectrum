# Spectrum Chess · Predict the board, move and clock

[Results](../results/spectrum/echo/report.md) · [Frozen protocol](ECHO-PROTOCOL.md) · [Native model](echo.cpp) · [Saved state](../results/spectrum/echo/model.json) · [Roadmap](../ROADMAP.md#where-we-are)

**See the model predict castling.** Build the offline page with Python 3.12 from the repository root and open it in a browser that supports BigInt. No engine, server or GPU is needed.

~~~sh
python binary/echo_build.py Spectrum-Chess.html
~~~

1. **Predict** opens just before Black castles in a human game. Click **Prediction** to see the model change four squares, then **Human** to see the recording. Try another move from the ranked list. The arrow shows the proposed action. The pieces show the predicted result.
2. The clock bars show the chance of at least two seconds elapsing. Compare what a clock history suggests with what the model predicts after considering the chess position. These are saved forecasts from the experiment. The board and action forecasts run live.
3. **Play from here** takes over at the slider position. **Play a game** starts a new game in either color. **Model match** runs the two integer stages against one another. The default game ends in threefold repetition after 116 half-moves. The checkpoints stay fixed during use.
4. In **Spectrum Chess vs Chess Lab**, replay either extra game against the older practiced model. These are recordings. No Chess Lab weights enter the demo.

## What the model learns

The [referee](board_rules.js) supplies a grid of 64 signed piece labels and a menu. The model has to learn the *effects* of a move. During training it compares successive visible grids, records the changed tiles relative to the action and pairs the edits with a move-notation pattern. It reflects ranks and colors to reuse evidence from both sides. The algorithm is given the source and destination fields, a template alphabet, geometric threat tests and candidate context variables. It has no call to the referee's move executor.

Consider a quiet bishop move. Twelve observed displacement groups, plus their coarse fallback, shared a single learned result. The source empties, the bishop appears at the destination and the notation starts with B. A capture produces the same grid writes but different text. Merging these groups on the strength of grid agreement alone would lose the x in the move record. Castling changes additional tiles. Their offsets and contents are learned from the examples.

This applies [contextual equivalence](../docs/context.md) directly. For a context with joint outcome counts (6, 3), the stored primitive row is (2, 1) with scale 3. A (4, 2) context shares the same row. A (6, 4) context must stay distinct even though the same outcomes occur. Storing the scale permits exact reconstruction and later revision. The modal outcome drives the actual prediction. Lack of an observation is still a limitation. All tested promotions to bishop were unseen and the model held the previous frame.

**Choosing.** For each proposed move the model predicts a board first. A learned binary tree ranks alternatives using coordinates, the preceding action, displacement, tile identity, attacks, protection, checks and threats on the predicted grid. Splits use integer cross products. These approximate partitions for human behavior are separate from the exact distribution classes. The model uses a single forward step with no opponent reply search.

**Practice.** Both sides sample from that player using an integer generator. Terminal wins, draws and losses teach a second set of counts. For example, how often did the side with extra rooks win, and how did that change when an opponent threatened an exposed rook? The practiced player adds signed outcome contrasts on the predicted board. These observational associations can reflect other pieces or circumstances. They are not independent estimates of each piece's causal value.

**Time.** The same trained choice tree summarizes the current options before seeing the human move. A second prediction uses those summaries, board cues and past clock readings. Clock prediction never provides rewards or labels to the move selector. The two views of the grid and notation are closely related. Time is a recorded behavioral signal beyond those two descriptions. This is a structured chess model. The [next study](RAIL.md) adds simulated camera frames and audio. Transfer to real physical recordings remains open.

## Reproduce on CPU

The test used Linux x86-64, GCC 14, binutils, Python 3.12 and Node.js 24. No third-party packages. The [referee adapter](echo_ref.js) uses Node's blocking child-process pipes on Linux. Obtain the [same pinned PGN](https://raw.githubusercontent.com/EloiGomez/chess-rating-predictor/b15dea564a4a8b52b9ef3451e61027ac2f0b8d33/data/raw/lichess_sample.pgn) as [Chess Lab](BOARD.md#reproduce-on-cpu). Keep the original clock tags. Only the first 106,000 lines enter preparation. The two models share a training split, opening list, opponents and number of practice games. They differ in architecture, features, sampler, amount of computation and the way they predict consequences.

~~~sh
mkdir -p echo-repeat/out
python binary/board_data.py lichess_sample.pgn echo-repeat/data
g++ -std=c++17 -O3 -mgeneral-regs-only binary/echo.cpp -o echo-repeat/echo
python binary/echo_check.py --binary echo-repeat/echo --code-only
node binary/echo_ref.js export echo-repeat/data echo-repeat/train.txt
python binary/echo_clocks.py lichess_sample.pgn echo-repeat/data/train.json echo-repeat/train.clk
echo-repeat/echo fit echo-repeat/out echo-repeat/train.txt echo-repeat/train.clk
node binary/echo_ref.js self echo-repeat/echo echo-repeat/out

node binary/echo_ref.js export echo-repeat/data echo-repeat/test.txt test
python binary/echo_clocks.py lichess_sample.pgn echo-repeat/data/test.json echo-repeat/test.clk
echo-repeat/echo clock echo-repeat/out echo-repeat/test.txt echo-repeat/test.clk
node binary/echo_ref.js score echo-repeat/echo echo-repeat/data echo-repeat/out
python binary/echo_summary.py echo-repeat/out
python binary/echo_check.py echo-repeat/out --binary echo-repeat/echo --training-rows echo-repeat/train.txt --clock-inputs echo-repeat/test.txt echo-repeat/test.clk
python binary/echo_build.py Spectrum-Chess.html --source echo-repeat/out
node binary/echo_ui_check.js Spectrum-Chess.html
~~~

To audit the committed checkpoints and all saved matches without the original PGN, use `python binary/echo_check.py`. The optional training and clock inputs above also reconstruct the joint evidence and test that withholding the future leaves timing forecasts unchanged.

## Read the saved state

The [checkpoint](../results/spectrum/echo/model.json) consists of eleven tables of integers. The [browser player](echo_model.js) decodes them directly from decimal text as BigInt.

| Index | Contents |
|---|---|
| 0 | Format version, demonstrations, self-play games |
| 1 | Source and destination writes, extra offset and value pairs, then notation bytes |
| 2 | Modal edit index followed by outcome and reduced count pairs |
| 3 | Context key, distribution index and count multiplier |
| 4–6 | Full choice tree, no preceding move tree, coordinate and history tree |
| 7 | Outcome adjustment, signed evidence and support for each feature |
| 8–10 | Joint timing tree, clock control, position control |

Every tree row holds a feature index, cut, right-child index, smoothed rate in units of 1/65,536, positive count and sample count. A feature index of −1 marks a leaf. The left child immediately follows the parent. A game action packs six source bits, six destination bits and a promotion ID. See the [arithmetic bounds](ECHO-PROTOCOL.md#integer-contract-before-scoring) and [independent checks](echo_check.py).

## Repeat the fresh player check

The [confirmation](ECHO-FRESH.md) uses the original sample through line 123,000, beyond the training and first evaluation cutoff. Keep the same two checkpoints. Run the following after the original reproduction. The last command automatically verifies the added ledgers when they are present.

~~~sh
python binary/echo_fresh.py lichess_sample.pgn echo-repeat/fresh-games.json
node binary/echo_fresh.js echo-repeat/echo echo-repeat/data echo-repeat/fresh-games.json echo-repeat/out
python binary/echo_check.py echo-repeat/out --binary echo-repeat/echo
~~~

See [fresh scores](../results/spectrum/echo/fresh.json) and [all 1,280 new games](../results/spectrum/echo/fresh-games.json).
