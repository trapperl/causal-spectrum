# Can it teach itself chess and explain its moves?

**Attribution correction.** The [original player](training/chess_practice_original.cpp) did not discover its own features or use the project's contextual equivalence rule. The language learner did not select moves. This score belongs to a different engine from [Spectrum Chess](../../binary/ECHO.md).

**The chess engine was supplied with the rules, 30 features and an alpha–beta search.** Self-play tuned integer weights by mutation and selection. With Stockfish 19 limited to 50 milliseconds per move, the results suggest parity near its 1570 setting. A separate learner described recorded decisions afterwards. On an untouched test, 1,463 of 1,483 sentences (98.7%) were exactly right.

The project owner proposed this work. It is separate from the numbered requests. There are no gradients, backpropagation or transformer in either learner, and both learn with integers. [How it works and how to run it](../../binary/PLAY-AND-TELL.md) · [Chess scores](chess.json) · [Word scores](words.json)

## Chess against Stockfish

128 games per setting: 64 openings, each played from both sides. Our player looked four moves ahead, counting each side's move as one, and then followed captures. Stockfish had 50 milliseconds a move and one thread.

| Stockfish setting | Won | Drawn | Lost | Score |
|---|---:|---:|---:|---:|
| Skill 0, its weakest | 103 | 4 | 21 | 82% |
| Rated 1320, its lowest rating | 103 | 1 | 24 | 81% |
| Rated 1400 | 96 | 3 | 29 | 76% |
| Rated 1500 | 78 | 5 | 45 | 63% |
| **Rated 1600** | 53 | 1 | 74 | 42% |
| Rated 1700 | 38 | 2 | 88 | 30% |
| Skill 3 | 21 | 3 | 104 | 18% |
| Skill 5 | 13 | 3 | 112 | 11% |

**The even point is about 1571, with a 95% interval of 1543 to 1599.** It comes from fitting the usual rating curve to the five rated settings. This is a position on Stockfish's own scale at a very fast speed. It is not a human rating. Stockfish was used only as an opponent, and full-strength Stockfish is far stronger.

### 128 games you can replay

The games in the table were not saved, so 128 more were played at the lowest rating, on the same 64 openings with the same settings. The result was **107 wins, 2 draws and 19 losses**. All of them are in [games.pgn](games.pgn).

- **Stockfish:** version 19, official Linux build, `UCI_LimitStrength` on, `UCI_Elo` 1320, 50 ms a move, one thread, 16 MB of memory, no tablebases.
- **Our player:** fixed look-ahead of four moves plus captures, one thread, about 20 ms for the first move of a game. No opening book, no tablebases, no outside help.
- **Openings:** numbers 0 to 63 from the [Spectrum Chess test](../spectrum/echo/fresh.json). Each game's tags give the opening number and how many moves it supplied.

[explained-moves.json](explained-moves.json) has 20 example moves with the score of every legal move, the expected line, what followed and the commentary. The examples follow a fixed rule: the first own move at or after moves 20, 40 and 60, counting both sides, in each of the first eight games. Scores were recorded before the move was played. The sentences were made afterwards from that record alone, always choosing the most familiar wording. Across all 128 games, 20,427 of 20,485 sentences matched the facts exactly. The expected reply was played 959 of 4,047 times (24%).

**The commentary is honest about its judgment, which can be wrong.** In game 1 it said "I feel I am far ahead" at move 11, and lost.

## Against this project's earlier players

256 games each, on the 128 openings from the [Spectrum Chess test](../spectrum/echo/report.md).

| Opponent | Won | Drawn | Lost |
|---|---:|---:|---:|
| Spectrum Chess | 251 | 4 | 1 |
| Chess Lab, practice | 249 | 6 | 1 |
| Chess Lab, watch | 250 | 4 | 2 |
| Greedy | 254 | 2 | 0 |

These opponents spend much less effort looking ahead, so this compares whole players at different thinking budgets. It does not show that the learned values alone are better. The match against Chess Lab with search did not finish in its time limit and is not reported.

## What it worked out

It learned one number for each of 30 things it can notice. All began at zero. After 488,448 games in 15 minutes, 18 champions had replaced one another.

| | Pawn | Knight | Bishop | Rook | Queen |
|---|---:|---:|---:|---:|---:|
| Learned value | 51 | 235 | 205 | 586 | 1,117 |

- **It found the usual order from its own games.** The rook and queen came first, within four rounds.
- **It values a pair of bishops highly,** at 234 on top of the two bishops.
- **It learned to attack bigger pieces with its pawns,** and gave some value to pieces that reach more squares.
- Two runs from zero reached players of similar strength. The one used here beat the other 945 to 875 with 180 draws.

## Did it see the reply coming?

At each move it names the reply its own search thinks is best for the opponent. In the 1400 to 1700 games, Stockfish played exactly that move 5,411 of 19,781 times, or **27%**. This measures how often the two agree on the best reply. It is not a learned model of Stockfish. Stockfish also makes deliberate errors at these settings. We did not measure a baseline.

It does not learn during a game. When a prediction is wrong it searches again from the new position, but it does not notice or remember the surprise.

## Words

The words learner heard 30,000 pairs of facts and sentences from chess and Doom. Nobody marked which word went with which fact. The final test used newly recorded games and a second set of held-out fact combinations that was not used during development. It was run once.

| Lessons heard | All situations exactly right | Combinations never taught |
|---:|---:|---:|
| 300 | 114 of 1,483 | 5 of 201 |
| 1,000 | 443 | 42 |
| 3,000 | 1,184 | 165 |
| 10,000 | 1,435 | 190 |
| **30,000** | **1,463 (98.7%)** | **193 (96.0%)** |
| 30,000, facts shuffled between sentences | 9 | |

- **It groups words by the job they do.** From sentences alone it found that 64 different words are squares and that six are pieces, along with seven other kinds.
- **Chess:** sentences about its own move, such as "I take the knight on e5 with my bishop", were right in 1,146 of 1,149 situations. **Doom:** 108 of 114 overall, including 52 of 58 new button combinations.
- **Typical slips:** leaving out one of several Doom buttons, or "Next I want to castling my king."
- Two word memories taught separately and then added together spoke identically to one taught both. This was checked during development on 1,222 taught situations.

### A memory gap, found by Astra

Compare "My pawn captures the rook on a2." with "I take the rook on a2 with my pawn." After "the rook on a2", the last four words are the same, but one sentence should stop and the other should go on. The learner looks back four words, so it cannot tell which it is in. Astra built a test around this, and the learner scored 0 of 576.

**The same gap was hidden in our own results.** Taught chess alone, the learner got 697 of 981 taught situations right, and all but four of its misses were captures such as "I take the pawn on a2." with the piece left out. Adding Doom lessons raised this to 977. That looked like one skill helping another. It was luck: Doom also uses the word "on", which changed the count of facts left to say just enough to tell the two sentences apart.

| Learner | Chess lessons only | Doom lessons only | Both |
|---|---:|---:|---:|
| Published | 697 of 981 | 240 of 241 | 977 and 239 |
| **Remembers which named facts it has said** | **977** | 240 | 977 and 239 |

One yes-or-no memory per kind of named fact repairs it, without Doom. This follows Astra's proposal. We tested it on taught situations only, using [words_said.py](../../binary/words_said.py). The 98.7% final score belongs to the published learner and is unchanged.

## Limits

- **The chess player was given a lot.** It had the rules, the 30 features and the search. It learned how much each feature matters.
- **The sentences follow a hand-written teacher.** Claude wrote the example phrases, with a vocabulary of 196 words and symbols. The learner cannot hold a conversation or say something outside those patterns.
- **The words describe, they do not decide.** The facts come from the player's own search. Speaking does not change its moves.
- Chess training used an earlier version of the program, before it could blend several good changes. The current code includes blending, which these results do not test. [The exact training code and round-by-round history](training/README.md) are preserved.
- The strength estimate comes from one player, one speed and 640 rated games. No correction was made for multiple comparisons.

The learned values file and word memory stay on the owner's machine.
