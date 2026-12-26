# Full chess · What did self-play add?

[Play Chess Lab](../../../binary/BOARD.md) · [Roadmap](../../../ROADMAP.md#where-we-are) · [Frozen protocol and model](https://github.com/trapperl/causal-spectrum/blob/5650fb35399d39c6a1cc2c61032aa560c8f10588/binary/BOARD-PROTOCOL.md) · [Scores](scores.json) · [Full games in PGN](full.pgn)

**The player trained on 3,052 human games could finish a game from the standard starting position. One round of self-play improved its score from 304 to 337.5 points in 512 games against two fixed opponents.** It won 57 more games. The largest gain came against the simpler opponent. With the original policy playing White and the practiced policy playing Black, the default demo ends in 24…Qf1#. Swapping colors gives a repetition draw.

## Matched games

Both versions played White and Black against each opponent from 128 distinct opening positions. Each opening followed eight half-moves of a real held-out game. The evaluation excluded opening positions seen at that depth in imitation training, development or self-play. A win scores one point, a draw half and a loss zero. The opponents stay fixed even when the tested player uses lookahead.

| Player | Wins | Draws | Losses | Points out of 512 | Score rate |
|---|---:|---:|---:|---:|---:|
| [Imitation](games-watch.json) | 189 | 230 | 93 | 304 | 59.4% |
| [After self-play](games-practice.json) | 246 | 183 | 83 | 337.5 | 65.9% |
| [Imitation with search](games-watch-search.json) | 285 | 197 | 30 | 383.5 | 74.9% |
| [After self-play with search](games-practice-search.json) | 336 | 155 | 21 | 413.5 | 80.8% |

**Primary comparison, no opponent search.** Self-play improved the point total on 62 openings, worsened it on 31 and tied on 35. The prespecified two-sided sign test on non-tied blocks gives p = .00171. The gain was 6.54 percentage points of the possible score. Related openings can still share patterns. This experiment used one training seed and two opponents. It establishes a gain in this suite and gives no human rating.

| Fixed opponent, 256 games each | Imitation W / D / L | Practiced W / D / L | Change in points |
|---|---:|---:|---:|
| Original imitation player | 72 / 112 / 72 | 89 / 93 / 74 | +7.5 |
| Independent capture heuristic | 117 / 118 / 21 | 157 / 90 / 9 | +26 |

The first row starts at 50% by construction because the original player faces an identical copy with colors reversed. The practiced model scored 52.9% head-to-head. It lost two more games against that opponent while converting more draws into wins. The other opponent looks for mate, then ranks immediate captures, promotions, exposure and checks with fixed values. These values never enter training.

**Secondary comparison.** With the same two-ply search on each tested player, self-play added 30 points. The practiced version improved 62 opening blocks, lost 29 and tied 37. The lookahead itself improved the unpracticed score by 79.5 points. Both added computation. The search examines the five highest-ranked candidates and opposing legal replies. It is a small heuristic search.

**From move one.** Sixteen extra games started with all pieces at home. They are in [full.pgn](full.pgn) and excluded from the opening comparison. Without search, imitation checkmated the capture heuristic as White on move 19 and drew as Black. Its two mirror games drew. After practice the model beat the heuristic in both colors, beat imitation as Black and drew as White. These deterministic examples illustrate play. The paired suite above measures the change across positions.

## What watching taught the model

We used a [pinned PGN sample](https://github.com/EloiGomez/chess-rating-predictor/blob/b15dea564a4a8b52b9ef3451e61027ac2f0b8d33/data/raw/lichess_sample.pgn) of standard rated games from the [Lichess open database](https://database.lichess.org/) under CC0. The first 106,000 lines contained 5,273 records with moves. The filter removed 16 tagged bot games, 1,701 games outside the normal-ending criteria, 84 short or incomplete games and 100 with player overlap. Account tags cannot independently establish who sat at a keyboard.

| Split | Complete games | Distinct accounts | Recorded half-moves |
|---|---:|---:|---:|
| Training | 3,052 | 5,674 | 196,121 |
| Development | 64 | 128 | 4,470 |
| Held out | 256 | 512 | 17,127 |

No account, game ID or complete move sequence crossed splits. The 256 test games had 245 distinct positions after eight half-moves. Of those 256 games, 79 reached a position seen at that depth in training. After removing all blocked and repeated openings, 174 distinct openings qualified for the match suite. We used the first 128. All 256 games remained in the prediction test, including their familiar opening moves.

| Method | First choice before safety filter | Illegal first choices | Correct legal move and next board | Human move in top three |
|---|---:|---:|---:|---:|
| Training move frequency | 1,347 | 1,820 | 1,991 (11.6%) | 4,287 (25.0%) |
| Imitation | 5,918 | 60 | 5,943 (34.7%) | 10,114 (59.1%) |
| After self-play | 6,030 | 63 | 6,059 (35.4%) | 10,291 (60.1%) |

All counts use 17,127 predictions. Before the final filter, candidate generation already obeys piece motion, occupancy and move history. The first column counts exact predictions before rejecting moves that leave the moving king attacked or violate castling safety. The illegal count rose from 60 to 63 after practice. The playing interface always enforces the rules. The next board comes from executing the selected move with the supplied referee. Exact next-board accuracy therefore tracks move accuracy. We did not train a vision model to reconstruct chessboards.

On the first eight half-moves, legal accuracy was 16.6% for frequency, 31.6% for imitation and 32.2% after practice. On the remaining 15,079 decisions it was 10.9%, 35.1% and 35.8%. Human play can continue past a claimable draw. We scored the recorded decisions as played. The computer matches claim repetition and fifty-move draws automatically. Repetition accounted for 765 of 2,064 evaluation endings, including the extra initial-board games. Repeated maneuvers remain a real weakness.

## Training, cost and checks

The [imitation policy](../../../binary/board_fit.js) learned from the moves alone using hand-designed features. We supplied rules, attacks and observations of the current position. Ratings, clocks, engine annotations and human game results were excluded from fitting. The [self-play stage](../../../binary/board_practice.js) sampled both sides from the same imitation policy from move one. Its 2,048 games ended in 1,657 checkmates, 96 stalemates, 109 fifty-move draws, 151 insufficient-material draws and 35 repetitions. It trained a 34-coefficient outcome evaluator on 71,972 sampled boards. One evaluator is added after the batch. No weight changes happen during a browser game.

The [saved model](model.json) contains both versions and the frequency baseline in 57,923 bytes of JSON. The [practice record](practice.json) includes seeds, prefixes, three example games and a digest of the complete run. The evaluator learned positive coefficients for having extra material, with a larger weight for a queen than for a rook or pawn. The identities of the pieces and the exposure features were supplied.

On this CPU, Node.js 24.24.0 used 35.44 process seconds for imitation, 13.06 for self-play and outcome fitting and 28.06 for evaluation and export of the JSON logs. Peak resident memory during fitting was about 599 MiB. The four game batches including the extra starts used about 2.06, 4.11, 3.76 and 8.34 CPU seconds respectively in table order. Timings include opponents and rules, and different games lasted different numbers of turns. This is floating-point CPU work. No GPU or transformer was involved.

A second run from the original sample reproduced all eight JSON outputs byte for byte. An independent check with [chess.js v0.13.4](https://github.com/jhlywa/chess.js/tree/v0.13.4) matched every legal move set and resulting FEN in the 256 human test games. It also verified all 111,842 played half-moves including prefixes, outcomes and terminal reasons across all 2,064 evaluation games. The local [verifier](../../../binary/board_verify.js) replays every game and recomputes the scores. The referee recognizes common material draws. It does not prove every possible blocked dead position.

[Reproduce the experiment](../../../binary/BOARD.md#reproduce-on-cpu) · [First 12 held-out records](watch.json) · [See the earlier rook-only study](../practice/self-scores.json)
