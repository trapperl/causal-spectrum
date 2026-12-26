# Spectrum Chess · What survived the integer rebuild?

[Play the model](../../../binary/ECHO.md) · [Frozen learner and protocol](https://github.com/trapperl/causal-spectrum/blob/c1059f57907712e439227ed9d8c8d100a69def6d/binary/ECHO-PROTOCOL.md) · [Original comparison](../board/report.md) · [Scores](scores.json) · [Paired analysis](analysis.json) · [Roadmap](../../../ROADMAP.md#where-we-are)

**Spectrum Chess scored 364 out of 512 against the fixed opponents. Chess Lab scored 337.5. Direct play between the two practiced models was nearly even.** The integer model also predicted 376 more human moves after legality filtering. It relied more heavily on that filter.

We trained from an empty state on the [same human games](../../../binary/BOARD-PROTOCOL.md), then played 2,048 full games against itself. Only the external benchmark ran the earlier gradient model. All fitting, self-play decisions, updates, learned board predictions and action ranking in Spectrum Chess used integer operations on CPU. The external referee supplies structured board observations, menus and outcomes. It executes the chosen moves.

## How well did it play?

All four players faced the frozen Chess Lab imitation model and the same capture heuristic from 128 opening positions each, in both colors. No opponent reply search. One point per win, half per draw.

| Player | Wins | Draws | Losses | Points / 512 | Rate |
|---|---:|---:|---:|---:|---:|
| [Chess Lab after watching](../board/games-watch.json) | 189 | 230 | 93 | 304 | 59.4% |
| [Spectrum after watching](games-watch.json) | 221 | 227 | 64 | 334.5 | 65.3% |
| [Chess Lab after practice](../board/games-practice.json) | 246 | 183 | 83 | 337.5 | 65.9% |
| [Spectrum after practice](games-practice.json) | 262 | 204 | 46 | **364** | **71.1%** |

**Self-play added 29.5 points** for Spectrum. Its total improved on 60 openings, regressed on 27 and tied on 41 (paired two-sided sign p = .00052). Against Chess Lab's practiced benchmark score, Spectrum improved 60 openings, lost ground on 38 and tied 30 (p = .0334). The original watch player was one of the opponents, so the earlier model's pre-practice mirror score against it was 50% by construction.

| Opponent | Spectrum before practice W / D / L | After practice W / D / L | Change |
|---|---:|---:|---:|
| Frozen Chess Lab imitation | 84 / 116 / 56 | 97 / 121 / 38 | +15.5 |
| Capture heuristic | 137 / 111 / 8 | 165 / 83 / 8 | +14 |
| Extra direct match against practiced Chess Lab | 62 / 116 / 78 | 66 / 123 / 67 | +7.5 |

**In the direct match**, practiced Spectrum earned 127.5 points against Chess Lab's 128.5. It won 43 opening pairs, lost 43 and tied 42 (p = 1). Almost all its advantage in the fixed suite came from playing the old imitation opponent better than the old practiced model did, 157.5 versus 135.5 points. Against the heuristic the scores were 206.5 versus 202. This gives no basis for an Elo estimate or a general claim of superior play. Chess Lab with its optional two-ply search scored 413.5 in the previous study. The integer player has no equivalent search here.

**Opening overlap.** The original opening list excluded training, development and original practice positions at depth eight. Six of these positions occurred in the new self-play. Removing them leaves 122 paired openings. The new player still improved with practice, from 320 to 348.5 out of 488. Practiced Chess Lab scored 323. The 25.5-point difference favored Spectrum on 58 openings, favored Chess Lab on 35 and tied on 29 (p = .0220). Direct play tied at 122 points each out of 244. This is a sensitivity check. The primary totals preserve the original opening set.

The [ledgers](games-practice.json) also include games from the standard starting board, outside all opening tests. After practice, Spectrum beat the capture heuristic in both colors. Against the older practiced model, it lost as White and drew as Black. Both direct games are available in the demo. The result uses one seed, shared opening families and an existing benchmark whose earlier scores were known. Treat the individual sign probabilities as descriptive, without adjustment for multiple comparisons.

## Predicting what a human does

The 256 games contain 17,127 half-moves from 512 accounts excluded from fitting. Geometric candidates already obey movement, occupancy and special-move history. The final legality filter checks king safety, including castling through check.

| Player | Correct before filter | Illegal first choices | Correct after filter | In top three after filter |
|---|---:|---:|---:|---:|
| Chess Lab before practice | 5,918 | 60 | 5,943 (34.7%) | 10,114 |
| Spectrum before practice | 5,964 | 824 | 6,339 (37.0%) | 10,721 |
| Chess Lab after practice | 6,030 | 63 | 6,059 (35.4%) | 10,291 |
| Spectrum after practice | 5,979 | 909 | **6,435 (37.6%)** | **10,904** |

After practice Spectrum led on 158 games, trailed on 78 and tied on 20 by correct legal predictions. It matched 759 of the first 2,048 opening half-moves and 5,676 of the remaining 15,079. Before the safety filter, Spectrum had 51 fewer correct first choices than practiced Chess Lab. It proposed illegal moves 5.31% of the time versus 0.37%. Automated games always used the legal list. The supervised choice fit sees legal alternatives, so illegal candidates are outside that training distribution.

**Does the previous action help?** The full watch model got 6,339 correct. Removing the preceding action at test time dropped it to 5,971. Swapping it across games dropped it to 5,953. A separate model trained without that history got 6,320. The small 19-move advantage over retraining was inconclusive (115 games better, 96 worse, 45 tied, p = .215). Coordinates and previous action alone got 4,506, still using a geometry-dependent menu. Disruption shows reliance on history. It does not establish an advantage over a good board-only model.

## Predicting the consequences of an action

The [learned memory](model.json) records 104 observed combinations of relative grid edits and notation templates. It maps 159 fine and fallback contexts to 98 distinct empirical distributions using [contextual equivalence](../../../docs/context.md). Eighty-one contexts contained more than one joint outcome. Every original count can be reconstructed. This is a lossless grouping of observed conditional rows. Learning the move-ranking and clock trees also uses approximate partitions and hand-designed chess features. These results evaluate the whole system, without isolating a playing-strength gain from compression itself.

| Input at prediction time | Exact visible next board | Exact algebraic notation |
|---|---:|---:|
| Current board and the recorded action | 17,127 / 17,127 | 16,581 / 17,127 |
| Current board and a sampled different legal action | 16,914 / 16,917 | 16,425 / 16,917 |
| Current board and the practiced model's own choice, scored against the human | 6,435 / 17,127 | 6,361 / 17,127 |

The first row includes 409 castles, 54 promotions and four en passant captures. The model also reconstructed every board at the end of 2,024 eight-half-move windows given only the initial grid and subsequent actions. Keeping the initial grid unchanged succeeded once. These are action-conditioned forecasts of piece tiles. They omit castling rights, en passant flags and move counters. They do not require guessing eight human moves.

**The three board misses were all promotions to bishop**, on e7–e8, d7×c8 and h2–h1. Training had no matching promotion outcome. The model returned the old grid and a question mark. This is a useful counterexample to inferring complete rules from the perfect recorded-action score. Exact notation is harder because the model must also handle source disambiguation and distinguish check from mate.

## Does the model predict anything beyond the board?

The clock records something a notation converter cannot recover. Before revealing the human move, the model used the distribution of choices, board features and past clock readings to estimate whether at least two seconds would elapse. We excluded each player's first move and two training games with incomplete clocks. Whole-second timestamps are coarse, especially in fast games. This measures recorded delay, including any connection or clock effects.

| Timing inputs | Correct / 16,615 | Brier error ↓ |
|---|---:|---:|
| Position, move history and ply | 11,719 | .19605 |
| Past clocks and ply | 12,685 | .16077 |
| Equal average of separate forecasts | 12,630 | .16608 |
| Joint model with board summaries swapped across games at matching ply | 12,518 | .16815 |
| Joint model with aligned streams | **12,870** | **.15686** |

The joint model cut squared probability error by 2.43% relative to the clock-only model and improved 151 of 256 games (105 worse, p = .00482). It beat the separate average on 171 games. Hiding the current action, next grid and notation and inverting the target labels left all 16,615 forecasts unchanged. See the [timing rows](clock.tsv) and [per-game evidence](analysis.json). The shared input includes both supplied geometry and learned choice summaries. The comparison does not isolate which feature caused the improvement. Clocks did not enter match decisions. This is evidence across structured chess and timing streams. General transfer across cameras, microphones and environments remains open.

## Resources and replay

- The [watch checkpoint](watch.json) used 239,684 bytes. The [practiced checkpoint](model.json) used 239,836 bytes, including the separate controls. Chess Lab's model file used 57,923 bytes. Only the outcome table and practice count changed. The [practice record](practice.json) covers 252,430 half-moves in 2,048 games, with 743 White wins, 688 Black wins and 617 draws.
- On an AMD EPYC 9V74 host, the single-threaded fit took 50.3 seconds elapsed and peaked at 249,588 KiB resident, including the control trees and 5,807,366 legal move examples. Self-play took 46.7 seconds including referee communication. Match and move scoring took 44.3 seconds plus 0.6 seconds for timing evaluation. Data export, compilation and verification are separate. Wall times vary. This matches game counts, not processing time or parameter budgets.
- The [arithmetic audit](../../../binary/echo_check.py) inspected 12,938 native instructions, found no floating-point or vector instructions, checked integer parameters and reconstructed every transition count. It covered project code and checked imports. It did not audit system libraries, the separate referee or old opponents. The [BigInt browser port](../../../binary/echo_model.js) matched native rankings in both modes at 746 positions and all 22,491 alternative board and notation forecasts. The [replay audit](../../../binary/echo_check.js) reproduced 42,305 decisions across all 1,548 evaluation games.
- A second fit and full run reproduced every result file and the offline demo byte for byte. Repeating one seed verifies determinism. Independent replication needs another sample. [Reproduce the run](../../../binary/ECHO.md#reproduce-on-cpu).
