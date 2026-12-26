# Milestone 5 · Learn full chess from recorded games, then play both sides

Freeze the [model](../results/spectrum/board/model.json), [training](board_fit.js), [self-play](board_practice.js), [referee](board_rules.js) and [scoring](board_score.js) before scoring the held-out predictions and matches. Record format, legality and split integrity were checked in advance, including replay with an independent chess implementation. No test predictions or match results were used to select the model.

## Inputs

Use the first 106,000 lines of the [June 2026 sample](https://github.com/EloiGomez/chess-rating-predictor/blob/b15dea564a4a8b52b9ef3451e61027ac2f0b8d33/data/raw/lichess_sample.pgn) of [Lichess standard rated games](https://database.lichess.org/) under CC0. [Preparation](board_data.py) removes annotated evaluations, clocks and numeric glyphs, excludes tagged bots, takes normal endings with at least 16 half-moves, and filters duplicate games. Reserve the first 256 eligible games with distinct accounts for evaluation, the next 64 for development and exclude all those players from the remaining training games. The trainer observes 196,121 moves in 3,052 games. Only prefixes and the demonstrated next move enter imitation. The test covers 17,127 moves from 512 other accounts.

## Policies

- The referee supplies the initial position, piece motion, special moves, king safety, transitions and terminal rules. The learner ranks moves with a sparse softmax fitted for five passes. Use the same coefficients for both colors by flipping ranks for Black. Human results, engines and hand-set piece prices do not train this policy.
- Starting from move one, sample both sides from the frozen imitation model at temperature .93. Play 2,048 games to completion, seed 779231. Use terminal scores to fit a 34-feature logistic board evaluator, sampling every third half-move after the first eight, with equal total weight per sampled game. The practiced policy adds twice the estimated outcome logit from the mover's perspective to the move score. Keep the original intact.
- This is one round of self-play and fitting. Scales 0, 1, 2, 4 and 8 scored 79.5, 84.5, 88, 86.5 and 84 points out of 128 in a development comparison using the first 32 development openings. Choose 2. We subsequently corrected the fixed capture opponent to value en passant as a pawn. No further scale selection.
- The optional search considers the top five moves, takes an immediate mate if found, otherwise subtracts .75 times the highest imitation logit of an opposing legal reply, or zero for a drawn child. Identical search procedure and reply policy on both versions. No clocks. Always claim threefold and fifty-move draws during automated play. The material draw check covers bare kings, a lone minor and bishops all on one color. No adjudication by a move cap or by material advantage.

## Primary comparison

Use the first 128 distinct eight-half-move positions in the test games that do not match an eight-half-move position in training, development or self-play. Play both colors against two fixed opponents, the original unsearched imitation model and an independent immediate-mate and safe-capture heuristic. Score 1 for a win, .5 for a draw and 0 for a loss. Compare the two **unsearched** versions on exactly the same 512 games per version. A win in this comparison requires more total points and more improved than worsened openings with two-sided exact sign probability below .05. Treat each opening as one paired block of four games and exclude ties from the test. Report ties, losses and component results. This comparison concerns these opponents and openings, with no Elo inference. The imitation mirror is symmetric by construction. Shared opening families can still correlate across blocks.

Separately report the same comparison with search and games from the initial board against each opponent in each color. Keep complete move histories and all terminal reasons.

## Prediction and retention

On every recorded human position rank geometric candidates for the current side before applying the final king-safety and castling-through-check mask. These candidates already obey piece motion and occupancy. Report the illegal first choice rate under that definition, top-one and top-three accuracy after filtering, and exact next FEN from executing the selected move. The rules supply the next board, so the exact board and exact move scores are coupled. Compare with a side-normalized training move-frequency baseline. Report the first eight half-moves separately, count repeated opening positions and retain the original checkpoint so the user can always return to it.

The trained checkpoint SHA-256 is `b5107f2d06cb9e85b0354f731cc4cc5b81bd0ca6ec0bba9b706d113324d694d3`.
