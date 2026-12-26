# Chess Lab · Watch, predict and play

[Roadmap](../ROADMAP.md#where-we-are) · [Results](../results/spectrum/board/report.md) · [Frozen test](BOARD-PROTOCOL.md) · [Trained model](../results/spectrum/board/model.json) · [Sixteen complete games in PGN](../results/spectrum/board/full.pgn)

**Comparison model.** Both the [imitation fit](board_fit.js) and the [outcome fit](board_practice.js) update floating-point weights with gradients. The referee supplies board transitions. This demo measures chess performance outside the [integer-only multimodal model requirements](../ROADMAP.md#where-we-are).

**[Try the new integer player](ECHO.md)** and see [both matched comparisons](../results/spectrum/echo/report.md).

## Play it

Run this from the repository root with Python 3.12 and open the HTML file in a browser. It contains both trained players, a chess referee and 12 recorded games. The file works offline without a server, account, engine installation or GPU.

~~~sh
python binary/board_build.py Chess-Lab.html
~~~

- **Model match** → **Start match** plays the imitation model as White against the practiced model as Black. With the default settings, Black delivers mate with 24…Qf1#. Swap colors to see a repetition draw. This is a live calculation using frozen weights.
- **Play a game** lets you choose a color and opponent. Select a piece and a highlighted destination. You can undo a turn, choose a promotion or start over. Turn on **Add two-ply lookahead** to let your opponent consider your reply.
- **Predict** opens a recorded game after four moves by each side. Click **Model** to preview the predicted board. Choose **Human** to reveal the actual next move and its rank. Change the model, move through the game or use **Play from here** to continue from the selected position as either side.

The human records come from the [open Lichess database](https://database.lichess.org/). We use move notation. The model has no camera for reading a physical board. A recording can stop at resignation or an agreed draw even when the last position is playable. During a new game the referee automatically claims a threefold repetition or a fifty-move draw.

## What learned from what?

The [earlier model](PRACTICE-CHESS.md) played one king-and-rook ending. Chess Lab fits a new player to whole games, starting with all 32 pieces. It does not import the rook policy, use an engine teacher or update the pendulum controller. This is a task-specific model within milestone 5. Transfer between these policies is still open.

**Watching.** The [referee](board_rules.js) supplies moves consistent with piece geometry, occupancy, pawn and castling history. Features describe the piece, displacement, source and target, checks, captures, attacks, support and phase of the game. We reflect ranks for Black so both sides share coefficients. A [softmax model](board_fit.js) learns to give higher scores to the actions people took. Each step sees the current position and the demonstrated next move. The fitter ignores ratings, outcome labels, engine annotations and future moves. It gets no numerical piece prices.

**Playing itself.** Both sides sample the same imitation policy at temperature .93 from the starting position. On each of the 2,048 completed games the [learner](board_practice.js) samples positions every third half-move after the opening. It learns to predict a White win, draw or loss as a target score of 1, .5 or 0 from 34 measurements including counts by piece type, exposed pieces, pawn advancement and king locations. Positions within a game divide its weight equally. This gives a board evaluator trained on actual outcomes.

**Choosing a move.** The [player](board_model.js) scores a candidate with the fitted imitation logit. The practiced player adds twice the estimated outcome logit for the resulting board from the moving side's perspective. The old policy is still available exactly. The extra evaluation costs CPU. Selecting the highest-ranked legal move requires no opponent search. The optional search checks possible replies to five shortlisted moves. It immediately takes mate in that shortlist and otherwise discounts moves that allow high-scoring replies. It does not exhaust the game tree.

This experiment tests one round of self-play. The weights stay fixed during the demo. The winning setting was chosen on development positions. It is possible to regress on individual openings even when average results improve.

## Reproduce on CPU

Use Python 3.12 and Node.js 24. No packages are required. Download the [pinned PGN sample](https://raw.githubusercontent.com/EloiGomez/chess-rating-predictor/b15dea564a4a8b52b9ef3451e61027ac2f0b8d33/data/raw/lichess_sample.pgn) from [EloiGomez/chess-rating-predictor](https://github.com/EloiGomez/chess-rating-predictor/tree/b15dea564a4a8b52b9ef3451e61027ac2f0b8d33). This is a sample of ordinary rated games released by Lichess under CC0. Keep the original file name. The [preparation script](board_data.py) expects the sample's one-line movetext format. It processes the first 106,000 lines and leaves account names out of its output.

~~~sh
python binary/board_data.py lichess_sample.pgn board-repeat/data
node binary/board_fit.js board-repeat/data board-repeat/imitation.json
node binary/board_practice.js board-repeat/imitation.json board-repeat/results
node binary/board_score.js board-repeat/data board-repeat/results
node binary/board_verify.js board-repeat/results board-repeat/full.pgn
python binary/board_build.py Chess-Lab.html --source board-repeat/results
node binary/board_ui_check.js Chess-Lab.html
~~~

Check the committed games independently of a new training run. The last command exports all 2,064 evaluation games, including eight-half-move prefixes where applicable.

~~~sh
python -m unittest discover -s binary -p 'test_board_data.py'
node binary/test_board_rules.js
node binary/test_board_fit.js
node binary/board_verify.js results/spectrum/board all-games.pgn --all
~~~

The archived logs encode a move as source + 64 × destination + 4096 × promotion. Squares count from a1 = 0 up to h8 = 63. The [exporter](board_verify.js) replays each move, checks the terminal result and converts the moves to standard algebraic notation. Use the [published scores](../results/spectrum/board/scores.json) to compare split digests, per-game accuracy and opening-level differences.
